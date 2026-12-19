# -*- coding: utf-8 -*-
"""用本人真实签名微调：先跑 K 折交叉验证看效果，再用全部真实数据训最终模型。"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler

from config import NUM_CLASSES, OUT_DIR, SYNTH_DIR, VOCAB_CHARS
from dataset import NpzDataset, RealDataset, ctc_collate
from model import build_model
from train import evaluate


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_combined(synth_set, real_set, indices, real_weight, seed):
    ds = ConcatDataset([synth_set, Subset(real_set, indices)])
    weights = [1.0] * len(synth_set) + [float(real_weight)] * len(indices)
    num_samples = len(synth_set) + real_weight * len(indices)
    gen = torch.Generator()
    gen.manual_seed(seed)
    sampler = WeightedRandomSampler(weights, num_samples=num_samples, replacement=True, generator=gen)
    return ds, sampler


def fine_tune(ckpt, synth_set, real_set, train_indices, args, device, out_dir=None):
    set_seed(args.seed)
    model = build_model(ckpt["model_name"], ckpt["num_classes"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    ds, sampler = make_combined(synth_set, real_set, train_indices, args.real_weight, args.seed)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        sampler=sampler,
        collate_fn=ctc_collate,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )
    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for images, targets, target_lengths, _ in loader:
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)
            logits = model(images)
            log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
            input_lengths = torch.full(
                (images.size(0),), logits.size(1), dtype=torch.long, device=device
            )
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += loss.item() * images.size(0)
            seen += images.size(0)
        scheduler.step()
        print(f"    fine-tune epoch {epoch:02d}/{args.epochs} loss={running / max(seen, 1):.4f}", flush=True)
    return model


def eval_real(model, real_set, indices, device, batch_size=32):
    loader = DataLoader(Subset(real_set, indices), batch_size=batch_size, collate_fn=ctc_collate)
    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    metrics, rows = evaluate(model, loader, device, criterion, collect=True)
    return metrics, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/transformer_v1/best.pt")
    parser.add_argument("--synth", default=str(SYNTH_DIR / "train.npz"))
    parser.add_argument("--real", default="data/real")
    parser.add_argument("--out", default="runs/transformer_real")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--real-weight", type=int, default=40, help="每条真实样本每轮被抽到的权重大概是合成样本的多少倍")
    parser.add_argument("--no-augment", action="store_true", help="关闭真实签名的随机增强")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if ckpt["num_classes"] != NUM_CLASSES:
        raise SystemExit("检查点的类别数与当前字表不一致，请先生成同字表的数据并训练")
    synth_set = NpzDataset(args.synth)
    real_set = RealDataset(args.real)
    real_train_set = RealDataset(args.real, augment=not args.no_augment)
    n_real = len(real_set)
    print(f"synth={len(synth_set)}  real={n_real}  folds={args.folds}  epochs={args.epochs}", flush=True)
    if n_real == 0:
        print("没有真实签名。先把照片放进 data/real/raw，再运行 prepare_real.py。")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 微调前（只用合成数据训练的模型）在真实数据上的表现
    pre_model = build_model(ckpt["model_name"], ckpt["num_classes"]).to(device)
    pre_model.load_state_dict(ckpt["state_dict"])
    pre_metrics, pre_rows = eval_real(pre_model, real_set, list(range(n_real)), device)
    print("零样本（未微调）真实签名:", json.dumps(pre_metrics, ensure_ascii=False), flush=True)
    with open(OUT_DIR / "zero_shot_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["gt", "pred", "edit_distance"])
        for text, pred, d in pre_rows:
            writer.writerow([text, pred, d])

    # K 折交叉验证
    cv_rows = []
    if args.folds >= 2:
        order = list(range(n_real))
        random.Random(args.seed).shuffle(order)
        chunks = [order[i::args.folds] for i in range(args.folds)]
        for fold in range(args.folds):
            test_idx = chunks[fold]
            train_idx = [i for i in order if i not in set(test_idx)]
            print(f"fold {fold + 1}/{args.folds}: train={len(train_idx)} test={len(test_idx)}", flush=True)
            model = fine_tune(ckpt, synth_set, real_train_set, train_idx, args, device)
            metrics, rows = eval_real(model, real_set, test_idx, device)
            cv_rows.append({"fold": fold + 1, "n": metrics["n"], **{k: metrics[k] for k in ("seq_acc", "char_acc")}})
            print(f"  fold {fold + 1} result:", json.dumps(metrics, ensure_ascii=False), flush=True)
            with open(OUT_DIR / f"fold{fold + 1}_predictions.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["gt", "pred", "edit_distance"])
                for text, pred, d in rows:
                    writer.writerow([text, pred, d])
        with open(OUT_DIR / "cv_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["fold", "n", "seq_acc", "char_acc"])
            writer.writeheader()
            writer.writerows(cv_rows)
        seq = [r["seq_acc"] for r in cv_rows]
        char = [r["char_acc"] for r in cv_rows]
        print(
            f"CV 平均：整串={sum(seq) / len(seq):.4f}  单字={sum(char) / len(char):.4f}",
            flush=True,
        )

    # 用全部真实数据训练最终模型
    print("训练最终模型（全部真实签名 + 合成数据）", flush=True)
    model = fine_tune(ckpt, synth_set, real_train_set, list(range(n_real)), args, device)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = Path(__file__).resolve().parent / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": ckpt["model_name"],
            "num_classes": NUM_CLASSES,
            "state_dict": model.state_dict(),
            "epoch": args.epochs,
            "note": "fine-tuned on synthetic + real signatures",
            "args": vars(args),
            "vocab": VOCAB_CHARS,
        },
        out_dir / "best.pt",
    )
    print("saved", out_dir / "best.pt", flush=True)


if __name__ == "__main__":
    main()
