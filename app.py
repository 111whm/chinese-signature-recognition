# -*- coding: utf-8 -*-
"""签名识别演示：网页上传图片或摄像头拍照。"""
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from config import VOCAB_CHARS
from model import build_model, ctc_greedy_decode
from preprocess import prepare_pil_image

ROOT = Path(__file__).resolve().parent
_REAL_CKPT = ROOT / "runs" / "transformer_real_300" / "best.pt"
DEFAULT_CKPT = _REAL_CKPT if _REAL_CKPT.exists() else ROOT / "runs" / "transformer_v1_300" / "best.pt"

st.set_page_config(page_title="手写中文签名识别", page_icon="✍️", layout="centered")
st.title("手写中文签名识别")
st.caption("白色背景、黑色笔迹、只拍签名本身，识别效果最好。")


@st.cache_resource
def load_model(path: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    vocab = ckpt.get("vocab", VOCAB_CHARS)
    if ckpt["num_classes"] != len(vocab) + 1:
        raise ValueError("检查点与当前字表长度不一致")
    model = build_model(ckpt["model_name"], ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab


def find_checkpoints():
    valid = []
    for p in sorted(ROOT.glob("runs/*/best.pt")):
        try:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
        except Exception:
            continue
        vocab = ckpt.get("vocab", VOCAB_CHARS)
        if ckpt["num_classes"] == len(vocab) + 1 and vocab == VOCAB_CHARS:
            valid.append(p)
    return valid


ckpts = find_checkpoints()
if not ckpts:
    st.error("还没有训练好的模型，请先运行 train.py。")
    st.stop()
names = [str(p.relative_to(ROOT)) for p in ckpts]
default_idx = names.index(str(DEFAULT_CKPT.relative_to(ROOT))) if DEFAULT_CKPT in ckpts else 0
choice = st.sidebar.selectbox("模型", names, index=default_idx)
model, vocab = load_model(str(ROOT / choice))
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
idx_to_char = {i + 1: ch for i, ch in enumerate(vocab)}

with st.expander(f"当前能认哪些字（共 {len(vocab)} 个）"):
    st.write("".join(vocab))

mode = st.radio("输入方式", ["上传图片", "摄像头拍照"], horizontal=True)
image = None
if mode == "上传图片":
    uploaded = st.file_uploader("选择签名图片", type=["png", "jpg", "jpeg", "bmp", "webp"])
    if uploaded is not None:
        image = Image.open(uploaded)
else:
    camera = st.camera_input("把签名对准镜头")
    if camera is not None:
        image = Image.open(camera)

if image is not None:
    arr = prepare_pil_image(image)
    x = torch.from_numpy(arr).float().unsqueeze(0).unsqueeze(0) / 255.0
    x = x.to(device)
    with torch.no_grad():
        logits = model(x)
    pred = ctc_greedy_decode(logits, idx_to_char)[0]
    st.success(f"识别结果：{pred or '（空）'}")
    st.write("模型看到的图像（32×128）：")
    st.image(255 - arr, width=384, clamp=True)
