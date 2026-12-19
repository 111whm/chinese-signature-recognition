# -*- coding: utf-8 -*-
"""把签名图片处理成模型要的 32x128 灰度图：墨迹亮、背景暗。"""
import numpy as np
from PIL import Image, ImageOps

from config import IMG_H, IMG_W


def otsu_threshold(gray: np.ndarray) -> int:
    """Otsu 自动阈值：找一个把图和字分开最清楚的灰度分界值。"""
    hist = np.bincount(gray.ravel().astype(np.uint8), minlength=256).astype(np.float64)
    total = gray.size
    sum_total = np.dot(np.arange(256), hist)
    w_b = 0.0
    sum_b = 0.0
    max_var = -1.0
    thresh = 127
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > max_var:
            max_var = var
            thresh = t
    return thresh


def prepare_pil_image(img: Image.Image, invert_auto: bool = True) -> np.ndarray:
    """输入任意签名图片，输出 uint8(32,128)，墨迹值高、背景值低。"""
    img = ImageOps.exif_transpose(img).convert("L")
    arr = np.asarray(img).astype(np.float32)

    # 深色背景、浅色字的图片先反过来
    if invert_auto and arr.mean() < 110:
        arr = 255.0 - arr

    thr = otsu_threshold(arr.astype(np.uint8))
    mask = arr < thr
    # 如果墨迹占比过大，多半是反色或有阴影，换一次反色再试
    if mask.mean() > 0.6:
        arr = 255.0 - arr
        thr = otsu_threshold(arr.astype(np.uint8))
        mask = arr < thr

    ys, xs = np.where(mask)
    if len(xs) == 0:
        crop = Image.fromarray(arr.astype(np.uint8))
    else:
        pad = 4
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(arr.shape[1], int(xs.max()) + 1 + pad)
        y1 = min(arr.shape[0], int(ys.max()) + 1 + pad)
        crop = Image.fromarray(arr[y0:y1, x0:x1].astype(np.uint8))

    crop = crop.resize((IMG_W, IMG_H), Image.BICUBIC)
    out = 255.0 - np.asarray(crop).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)
