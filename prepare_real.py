# -*- coding: utf-8 -*-
"""把 data/real/raw 里的本人签名照片批量登记到 labels.csv（默认都写名字）。"""
import argparse
import csv
from pathlib import Path

from config import REAL_DIR, STUDENT_NAME

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=str(REAL_DIR / "raw"))
    parser.add_argument("--text", default=STUDENT_NAME)
    parser.add_argument("--labels", default=str(REAL_DIR / "labels.csv"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    raw = Path(args.raw)
    labels = Path(args.labels)
    files = sorted(p for p in raw.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        print(f"{raw} 里没有图片")
        return
    existing = []
    if labels.exists() and not args.force:
        with open(labels, encoding="utf-8-sig", newline="") as f:
            existing = [r for r in csv.DictReader(f) if (r.get("filename") or "").strip()]
    if existing:
        print(f"{labels} 已有 {len(existing)} 条记录，未覆盖（要重写请加 --force）")
        return

    with open(labels, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "text"])
        for p in files:
            writer.writerow([f"raw/{p.name}", args.text])
    print(f"写入 {len(files)} 条记录：{labels}（标签统一为 {args.text}）")


if __name__ == "__main__":
    main()
