# -*- coding: utf-8 -*-
"""数据加载：合成数据（npz）和本人签名（图片 + labels.csv）。"""
import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

from config import CHAR_TO_IDX, IMG_H, IMG_W
from preprocess import prepare_pil_image


def encode_text(text: str) -> list:
    missing = [ch for ch in text if ch not in CHAR_TO_IDX]
    if missing:
        raise ValueError(f"样本 '{text}' 含有字表外的字: {''.join(missing)}")
    return [CHAR_TO_IDX[ch] for ch in text]


class NpzDataset(Dataset):
    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        self.images = data["images"]
        self.texts = [str(t) for t in data["texts"]]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        img = torch.from_numpy(self.images[idx]).float().unsqueeze(0) / 255.0
        text = self.texts[idx]
        return img, encode_text(text), text


def augment_pil_image(img: Image.Image) -> Image.Image:
    """对真实签名做随机几何和笔画扰动；只在微调训练时用。"""
    img = img.convert("L")
    # 小角度旋转
    img = img.rotate(
        random.uniform(-4.0, 4.0), resample=Image.BICUBIC, expand=True, fillcolor=255
    )
    w, h = img.size
    # 缩放 + 轻微斜切 + 平移
    scale = random.uniform(0.9, 1.1)
    shear = random.uniform(-0.06, 0.06)
    nw, nh = max(16, int(w * scale)), max(16, int(h * scale))
    tx = random.uniform(-0.04, 0.04) * w
    ty = random.uniform(-0.04, 0.04) * h
    a = 1.0 / scale
    e = 1.0 / scale
    c = -shear * nh / 2 + (w - nw) / 2 - tx / scale
    f = (h - nh) / 2 - ty / scale
    img = img.transform(
        (nw, nh), Image.AFFINE, (a, shear, c, 0, e, f),
        resample=Image.BICUBIC, fillcolor=255,
    )
    # 笔画变粗/变细
    r = random.random()
    if r < 0.35:
        img = img.filter(ImageFilter.MinFilter(3))
    elif r < 0.70:
        img = img.filter(ImageFilter.MaxFilter(3))
    # 轻微模糊
    if random.random() < 0.30:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 0.8)))
    return img


class RealDataset(Dataset):
    """本地签名图片。labels.csv 两列：filename,text。"""

    def __init__(self, folder, labels_csv=None, augment=False):
        self.folder = Path(folder)
        self.augment = augment
        if labels_csv is None:
            labels_csv = self.folder / "labels.csv"
        self.items = []
        if labels_csv.exists():
            with open(labels_csv, encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    fn = (row.get("filename") or "").strip()
                    text = (row.get("text") or "").strip()
                    if fn and text:
                        self.items.append((self.folder / fn, text))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, text = self.items[idx]
        pil = Image.open(path)
        if self.augment:
            pil = augment_pil_image(pil)
        img = prepare_pil_image(pil)
        if self.augment:
            arr = img.astype(np.float32)
            arr = arr * random.uniform(0.85, 1.15) + random.uniform(-0.02, 0.02) * 255
            img = np.clip(arr, 0, 255).astype(np.uint8)
        img = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        return img, encode_text(text), text


def ctc_collate(batch):
    images = torch.stack([item[0] for item in batch])
    targets = []
    lengths = []
    texts = []
    for _, labels, text in batch:
        targets.extend(labels)
        lengths.append(len(labels))
        texts.append(text)
    return (
        images,
        torch.tensor(targets, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
        texts,
    )
