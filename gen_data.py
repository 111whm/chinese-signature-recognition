# -*- coding: utf-8 -*-
"""生成合成中文签名数据集（字体渲染 + 随机扰动）。"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from config import (
    FONT_FILES,
    IMG_H,
    IMG_W,
    STUDENT_NAME,
    SYNTH_DIR,
    TARGET_TEXTS,
    VOCAB_CHARS,
)
from preprocess import prepare_pil_image

WINDOWS_FONTS = Path(r"C:\Windows\Fonts")
_font_cache = {}


def get_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    key = (name, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(str(WINDOWS_FONTS / name), size)
    return _font_cache[key]


def available_fonts() -> list:
    fonts = [f for f in FONT_FILES if (WINDOWS_FONTS / f).exists()]
    if not fonts:
        raise FileNotFoundError("在 C:\\Windows\\Fonts 没有找到可用的中文字体")
    return fonts


def random_text(rng: random.Random) -> str:
    if rng.random() < 0.22:
        text = rng.choice(TARGET_TEXTS)
    else:
        length = rng.randint(2, 4)
        text = "".join(rng.choice(VOCAB_CHARS) for _ in range(length))
    return text


def render_one(text: str, rng: random.Random, fonts: list) -> np.ndarray:
    """渲染一条文字，返回 uint8(32,128)，墨迹亮。"""
    name = rng.choice(fonts)
    size = rng.randint(56, 104)
    font = get_font(name, size)
    stroke = rng.choice([0, 0, 0, 1, 1, 2])

    canvas_w = size * len(text) + 140
    canvas_h = int(size * 1.8) + 100
    canvas = Image.new("L", (canvas_w, canvas_h), 255)
    draw = ImageDraw.Draw(canvas)
    fill = rng.randint(0, 55)
    x = rng.randint(50, 80)
    y = rng.randint(35, 60)
    draw.text((x, y), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=fill)

    # 旋转、轻微斜切
    angle = rng.uniform(-6.0, 6.0)
    canvas = canvas.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=255)
    shear = rng.uniform(-0.10, 0.10)
    w, h = canvas.size
    canvas = canvas.transform(
        (w, h),
        Image.AFFINE,
        (1, shear, -shear * h / 2, 0, 1, 0),
        resample=Image.BICUBIC,
        fillcolor=255,
    )

    # 笔画变粗/变细
    if rng.random() < 0.35:
        canvas = canvas.filter(ImageFilter.MinFilter(3))  # 黑色区域扩大 = 变粗
    elif rng.random() < 0.35:
        canvas = canvas.filter(ImageFilter.MaxFilter(3))  # 黑色区域缩小 = 变细

    # 轻微模糊
    if rng.random() < 0.4:
        canvas = canvas.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))

    arr = prepare_pil_image(canvas, invert_auto=False).astype(np.float32) / 255.0
    # 亮度/对比度/噪声
    arr = arr * rng.uniform(0.75, 1.25) + rng.uniform(-0.06, 0.06)
    sigma = rng.choice([0.0, 0.0, 0.02, 0.05])
    if sigma > 0:
        arr = arr + np.random.normal(0, sigma, arr.shape).astype(np.float32)
    arr = np.clip(arr, 0, 1)
    return (arr * 255).astype(np.uint8)


def make_split(n: int, seed: int, out_path: Path, fonts: list, samples: int = 0) -> None:
    rng = random.Random(seed)
    np.random.seed(seed)
    images = np.empty((n, IMG_H, IMG_W), dtype=np.uint8)
    texts = []
    start = time.time()
    for i in range(n):
        text = random_text(rng)
        images[i] = render_one(text, rng, fonts)
        texts.append(text)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{n}  {time.time() - start:.1f}s", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, images=images, texts=np.array(texts))
    print(f"saved {out_path}  shape={images.shape}  {time.time() - start:.1f}s")
    if samples:
        save_sample_grid(images[:samples], texts[:samples], out_path.parent / "samples.png")


def save_sample_grid(images: np.ndarray, texts: list, path: Path, cols: int = 4) -> None:
    rows = min(len(images), 20)
    cols = min(cols, rows)
    rows = (rows + cols - 1) // cols
    cell_w, cell_h = IMG_W, IMG_H
    grid = Image.new("RGB", (cols * cell_w, rows * (cell_h + 18)), "white")
    draw = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype(str(WINDOWS_FONTS / "simhei.ttf"), 14)
    except OSError:
        font = ImageFont.load_default()
    for k in range(rows * cols):
        if k >= len(images):
            break
        i, j = divmod(k, cols)
        img = Image.fromarray(255 - images[k]).convert("RGB")
        grid.paste(img, (j * cell_w, i * (cell_h + 18)))
        draw.text((j * cell_w + 2, i * (cell_h + 18) + cell_h + 1), texts[k], fill="black", font=font)
    grid.save(path)
    print(f"saved sample grid {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=20000)
    parser.add_argument("--val", type=int, default=2000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=str, default=str(SYNTH_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out)
    fonts = available_fonts()
    print("使用字体:", fonts)
    print("字表:", VOCAB_CHARS)
    make_split(args.train, args.seed, out_dir / "train.npz", fonts)
    make_split(args.val, args.seed + 1, out_dir / "val.npz", fonts)
    make_split(args.test, args.seed + 2, out_dir / "test.npz", fonts, samples=20)


if __name__ == "__main__":
    main()
