# -*- coding: utf-8 -*-
"""根据训练日志和评测结果画图：训练曲线、准确率对比、模型结构示意图。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config import OUT_DIR, ROOT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "STKAITI"]
plt.rcParams["axes.unicode_minus"] = False


def read_history(run_dir: Path):
    rows = []
    with open(run_dir / "history.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    return rows


def plot_history(run_dir: Path, out_png: Path, title: str = "") -> None:
    rows = read_history(run_dir)
    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(epochs, [r["train_loss"] for r in rows], label="训练损失")
    axes[0].plot(epochs, [r["val_loss"] for r in rows], label="验证损失")
    axes[0].set_xlabel("训练轮数")
    axes[0].set_ylabel("CTC 损失")
    axes[0].set_title("损失曲线")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, [r["seq_acc"] for r in rows], label="整串准确率")
    axes[1].plot(epochs, [r["char_acc"] for r in rows], label="单字准确率")
    axes[1].set_xlabel("训练轮数")
    axes[1].set_ylabel("准确率")
    axes[1].set_title("验证集准确率")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print("saved", out_png)


def plot_compare(run_dirs, labels, out_png: Path) -> None:
    metrics = []
    for d in run_dirs:
        with open(Path(d) / "metrics.json", encoding="utf-8") as f:
            metrics.append(json.load(f))
    seq = [m.get("test_seq_acc", 0) * 100 for m in metrics]
    char = [m.get("test_char_acc", 0) * 100 for m in metrics]
    x = range(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar([i - width / 2 for i in x], seq, width, label="整串准确率")
    ax.bar([i + width / 2 for i in x], char, width, label="单字准确率")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("准确率 (%)")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, (s, c) in enumerate(zip(seq, char)):
        ax.text(i - width / 2, s + 1, f"{s:.1f}", ha="center", fontsize=9)
        ax.text(i + width / 2, c + 1, f"{c:.1f}", ha="center", fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print("saved", out_png)


def box(ax, x, y, w, h, text, fc="#eef4ff", ec="#4a6fa5", fontsize=10):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.4,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="->", mutation_scale=14, linewidth=1.4, color="#444"
        )
    )


def plot_model(out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3)
    ax.axis("off")
    box(ax, 0.2, 1.0, 1.5, 1.0, "输入签名\n32×128 灰度图")
    box(ax, 2.1, 1.0, 1.8, 1.0, "卷积特征提取\n（5 个卷积块）")
    box(ax, 4.3, 1.0, 1.5, 1.0, "位置编码\n+ 线性映射")
    box(ax, 6.2, 0.85, 1.9, 1.3, "Transformer\n编码器 × 3\n（4 头自注意力）", fc="#e9f7ef", ec="#3c8c5a")
    box(ax, 8.5, 1.0, 1.1, 1.0, "线性层\n301 类")
    box(ax, 9.9, 1.0, 1.0, 1.0, "CTC\n解码")
    box(ax, 9.9, 0.05, 1.0, 0.7, "识别文字\n“示例”", fc="#fff6e5", ec="#b27b2d")
    arrow(ax, 1.7, 1.5, 2.1, 1.5)
    arrow(ax, 3.9, 1.5, 4.3, 1.5)
    arrow(ax, 5.8, 1.5, 6.2, 1.5)
    arrow(ax, 8.1, 1.5, 8.5, 1.5)
    arrow(ax, 9.6, 1.5, 9.9, 1.5)
    arrow(ax, 10.4, 1.0, 10.4, 0.75)
    ax.text(5.5, 0.35, "输入 1×32×128 → 特征 32×256 → 序列长度 32 → 每个位置输出 301 类概率",
            ha="center", fontsize=9, color="#555")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", out_png)


def plot_scale(out_png: Path) -> None:
    """100 字 vs 300 字（各自合成测试集）准确率对比。"""
    runs = [ROOT / "runs" / "transformer_v1" / "metrics.json",
            ROOT / "runs" / "transformer_v1_300" / "metrics.json"]
    labels = ["100 字", "300 字"]
    metrics = []
    for p in runs:
        with open(p, encoding="utf-8") as f:
            metrics.append(json.load(f))
    seq = [m["test_seq_acc"] * 100 for m in metrics]
    char = [m["test_char_acc"] * 100 for m in metrics]
    x = range(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar([i - width / 2 for i in x], seq, width, label="整串准确率")
    ax.bar([i + width / 2 for i in x], char, width, label="单字准确率")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("准确率 (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    for i, (s, c) in enumerate(zip(seq, char)):
        ax.text(i - width / 2, s + 1.0, f"{s:.2f}", ha="center", fontsize=9)
        ax.text(i + width / 2, c + 1.0, f"{c:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print("saved", out_png)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("history")
    p.add_argument("--run", required=True)
    p.add_argument("--out", default=None)
    p = sub.add_parser("compare")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--out", default=str(OUT_DIR / "compare_models.png"))
    p = sub.add_parser("scale")
    p.add_argument("--out", default=str(OUT_DIR / "scale_compare.png"))
    sub.add_parser("model")
    args = parser.parse_args()

    if args.cmd == "history":
        run_dir = Path(args.run)
        out = Path(args.out) if args.out else OUT_DIR / f"{run_dir.name}_curves.png"
        plot_history(run_dir, out, title=run_dir.name)
    elif args.cmd == "compare":
        plot_compare(args.runs, args.labels, Path(args.out))
    elif args.cmd == "scale":
        plot_scale(Path(args.out))
    else:
        plot_model(OUT_DIR / "model_structure.png")


if __name__ == "__main__":
    main()
