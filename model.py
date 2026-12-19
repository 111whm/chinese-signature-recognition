# -*- coding: utf-8 -*-
"""模型：卷积提特征 + Transformer 做上下文 + CTC 输出文字；CRNN 作对照基线。"""
import torch
import torch.nn as nn


class ConvStem(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, 1, 1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(1, 32), nn.MaxPool2d(2, 2),
            block(32, 64), nn.MaxPool2d(2, 2),
            block(64, 128), nn.MaxPool2d((2, 1)),
            block(128, 192), nn.MaxPool2d((2, 1)),
            block(192, out_dim), nn.MaxPool2d((2, 1)),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=2)
        return x.permute(0, 2, 1)


class TransformerRecognizer(nn.Module):
    def __init__(
        self,
        num_classes,
        d_model=192,
        nhead=4,
        num_layers=3,
        dim_ff=512,
        dropout=0.1,
        max_len=64,
    ):
        super().__init__()
        self.stem = ConvStem(out_dim=256)
        self.proj = nn.Linear(256, d_model) if d_model != 256 else nn.Identity()
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        f = self.stem(x)
        f = self.proj(f)
        f = f + self.pos[:, : f.size(1)]
        f = self.encoder(f)
        f = self.norm(f)
        return self.head(f)


class CRNN(nn.Module):
    def __init__(self, num_classes, hidden=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.stem = ConvStem(out_dim=256)
        self.rnn = nn.LSTM(
            256,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        f = self.stem(x)
        f, _ = self.rnn(f)
        return self.head(f)


def build_model(name: str, num_classes: int) -> nn.Module:
    if name == "transformer":
        return TransformerRecognizer(num_classes)
    if name == "crnn":
        return CRNN(num_classes)
    raise ValueError(f"未知模型: {name}")


def ctc_greedy_decode(logits, idx_to_char: dict, blank: int = 0) -> list:
    """贪心解码：每一步取概率最大的字，去掉重复和空白符。"""
    ids = logits.argmax(dim=-1).detach().cpu().tolist()
    results = []
    for seq in ids:
        out = []
        prev = None
        for k in seq:
            if k != prev and k != blank:
                out.append(idx_to_char.get(k, "?"))
            prev = k
        results.append("".join(out))
    return results


def edit_distance(a: str, b: str) -> int:
    """把 a 改成 b 最少要增/删/换多少个字。"""
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return dp[-1]
