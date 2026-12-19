# -*- coding: utf-8 -*-
"""加载训练好的 best.pt，在指定数据集上评测并保存预测结果。"""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import OUT_DIR, VOCAB_CHARS
from dataset import NpzDataset, RealDataset, ctc_collate
from model import build_model, ctc_greedy_decode, edit_distance


@torch.no_grad()
def run_eval(model, loader, device, idx_to_char):
    model.eval()
    rows = []
    for images, _, _, texts in loader:
        logits = model(images.to(device))
        preds = ctc_greedy_decode(logits, idx_to_char)
        for text, pred in zip(texts, preds):
            rows.append((text, pred, edit_distance(text, pred)))
    n = len(rows)
    exact = sum(1 for t, p, _ in rows if t == p)
    edits = sum(d for _, _, d in rows)
    chars = sum(len(t) for t, _, _ in rows)
    return {
        "n": n,
        "seq_acc": exact / max(n, 1),
        "char_acc": 1.0 - edits / max(chars, 1),
        "edit_sum": edits,
    }, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="npz 文件或 real 数据集目录")
    parser.add_argument("--out", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    vocab = ckpt.get("vocab", VOCAB_CHARS)
    if ckpt["num_classes"] != len(vocab) + 1:
        raise SystemExit("检查点和当前字表长度不一致，请用对应版本的 config 再评测")
    idx_to_char = {i + 1: ch for i, ch in enumerate(vocab)}
    model = build_model(ckpt["model_name"], ckpt["num_classes"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    data_path = Path(args.data)
    if data_path.suffix == ".npz":
        ds = NpzDataset(args.data)
    else:
        ds = RealDataset(data_path)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=ctc_collate)
    metrics, rows = run_eval(model, loader, device, idx_to_char)
    name = args.out or f"{Path(args.checkpoint).parent.name}_{data_path.stem}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"{name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(OUT_DIR / f"{name}_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["gt", "pred", "edit_distance", "correct"])
        for text, pred, d in rows:
            writer.writerow([text, pred, d, int(text == pred)])
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
