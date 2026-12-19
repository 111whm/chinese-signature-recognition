# -*- coding: utf-8 -*-
"""报告用结果图：真实签名示例、微调前后对比。"""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import OUT_DIR, REAL_DIR

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def make_real_examples() -> None:
    pred_csv = OUT_DIR / "real_ft_real_predictions.csv"
    rows = list(csv.DictReader(open(pred_csv, encoding="utf-8")))
    idx = [0, 4, 9, 15, 19, 23, 27, 31]
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.2))
    for ax, i in zip(axes.flat, idx):
        img = Image.open(REAL_DIR / "raw" / f"{i + 1:03d}.png").convert("L")
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"第{i + 1}张 → {rows[i]['pred']}", fontsize=11)
        ax.axis("off")
    fig.suptitle("本人签名识别示例（微调后）", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "real_examples.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT_DIR / "real_examples.png")


def make_improvement() -> None:
    with open(OUT_DIR / "real_zero_shot_metrics.json", encoding="utf-8") as f:
        zero = json.load(f)
    with open(OUT_DIR / "cv_results.csv", encoding="utf-8") as f:
        cv = list(csv.DictReader(f))
    ft_seq = sum(float(r["seq_acc"]) for r in cv) / len(cv) * 100
    ft_char = sum(float(r["char_acc"]) for r in cv) / len(cv) * 100
    labels = ["微调前（零样本）", "微调后（5折交叉验证）"]
    seq = [zero["seq_acc"] * 100, ft_seq]
    char = [zero["char_acc"] * 100, ft_char]
    x = range(2)
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar([i - width / 2 for i in x], seq, width, label="整串准确率")
    ax.bar([i + width / 2 for i in x], char, width, label="单字准确率")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("准确率 (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left")
    for i, (s, c) in enumerate(zip(seq, char)):
        ax.text(i - width / 2, s + 1.5, f"{s:.1f}", ha="center", fontsize=9)
        ax.text(i + width / 2, c + 1.5, f"{c:.1f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "real_improvement.png", dpi=160)
    plt.close(fig)
    print("saved", OUT_DIR / "real_improvement.png")


def main() -> None:
    make_real_examples()
    make_improvement()


if __name__ == "__main__":
    main()
