# -*- coding: utf-8 -*-
"""训练脚本：CTC 损失，保存 best.pt 和 history.csv。"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import IDX_TO_CHAR, NUM_CLASSES, OUT_DIR, SYNTH_DIR, VOCAB_CHARS
from dataset import NpzDataset, ctc_collate
from model import build_model, ctc_greedy_decode, edit_distance


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device, criterion, collect=False):
    model.eval()
    total_loss = 0.0
    n = 0
    exact = 0
    edit_sum = 0
    gt_chars = 0
    rows = []
    for images, targets, target_lengths, texts in loader:
        images = images.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)
        logits = model(images)
        log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
        input_lengths = torch.full(
            (images.size(0),), logits.size(1), dtype=torch.long, device=device
        )
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        preds = ctc_greedy_decode(logits, IDX_TO_CHAR)
        total_loss += loss.item() * images.size(0)
        n += images.size(0)
        for text, pred in zip(texts, preds):
            d = edit_distance(text, pred)
            edit_sum += d
            gt_chars += len(text)
            exact += int(text == pred)
            if collect:
                rows.append((text, pred, d))
    metrics = {
        "loss": total_loss / max(n, 1),
        "seq_acc": exact / max(n, 1),
        "char_acc": 1.0 - edit_sum / max(gt_chars, 1),
        "n": n,
    }
    return metrics, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["transformer", "crnn"], default="transformer")
    parser.add_argument("--train", type=str, default=str(SYNTH_DIR / "train.npz"))
    parser.add_argument("--val", type=str, default=str(SYNTH_DIR / "val.npz"))
    parser.add_argument("--test", type=str, default=str(SYNTH_DIR / "test.npz"))
    parser.add_argument("--out", type=str, default="runs/transformer_v1")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  args={vars(args)}", flush=True)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = Path(__file__).resolve().parent / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_set = NpzDataset(args.train)
    val_set = NpzDataset(args.val)
    print(f"train={len(train_set)}  val={len(val_set)}", flush=True)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=ctc_collate,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=ctc_collate,
        num_workers=0,
    )

    model = build_model(args.model, NUM_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params={n_params / 1e6:.2f}M", flush=True)
    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = -1.0
    best_loss = math.inf
    history_path = out_dir / "history.csv"
    with open(history_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "val_loss", "seq_acc", "char_acc", "lr", "seconds"]
        )

    print(f"开始训练：{args.epochs} epoch，共 {len(train_loader)} 个 batch/epoch", flush=True)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running = 0.0
        seen = 0
        for step, (images, targets, target_lengths, _) in enumerate(train_loader, 1):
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
            if step % 100 == 0 or step == len(train_loader):
                print(
                    f"  epoch {epoch:02d} step {step}/{len(train_loader)} "
                    f"loss={running / seen:.4f}",
                    flush=True,
                )
        scheduler.step()
        val_metrics, _ = evaluate(model, val_loader, device, criterion)
        train_loss = running / max(seen, 1)
        seconds = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        with open(history_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{val_metrics['loss']:.6f}",
                    f"{val_metrics['seq_acc']:.6f}",
                    f"{val_metrics['char_acc']:.6f}",
                    f"{lr_now:.8f}",
                    f"{seconds:.1f}",
                ]
            )
        improved = val_metrics["seq_acc"] > best_acc or (
            abs(val_metrics["seq_acc"] - best_acc) < 1e-9 and val_metrics["loss"] < best_loss
        )
        if improved:
            best_acc = val_metrics["seq_acc"]
            best_loss = val_metrics["loss"]
            torch.save(
                {
                    "model_name": args.model,
                    "num_classes": NUM_CLASSES,
                    "state_dict": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch,
                    "metrics": val_metrics,
                    "vocab": VOCAB_CHARS,
                },
                out_dir / "best.pt",
            )
        print(
            f"epoch {epoch:02d}  train_loss={train_loss:.4f}  val_loss={val_metrics['loss']:.4f}  "
            f"seq_acc={val_metrics['seq_acc']:.4f}  char_acc={val_metrics['char_acc']:.4f}  "
            f"best={best_acc:.4f}  {seconds:.1f}s",
            flush=True,
        )

    test_path = Path(args.test)
    metrics = {"best_val_seq_acc": best_acc}
    if test_path.exists():
        ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        test_set = NpzDataset(args.test)
        test_loader = DataLoader(
            test_set,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=ctc_collate,
            num_workers=0,
        )
        test_metrics, rows = evaluate(model, test_loader, device, criterion, collect=True)
        metrics.update({f"test_{k}": v for k, v in test_metrics.items()})
        with open(OUT_DIR / f"{out_dir.name}_test_predictions.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["gt", "pred", "edit_distance", "correct"])
            for text, pred, d in rows:
                writer.writerow([text, pred, d, int(text == pred)])
        print("TEST:", json.dumps(metrics, ensure_ascii=False), flush=True)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
