# 中文手写签名识别（Transformer + CTC）

深度学习实践大作业 · 进阶题 3：中文手写签名识别

## 1. 项目简介

本项目完成中文手写签名图像的文本识别任务：输入一张签名图片，输出签名中的文字。模型以 Transformer 编码器为核心，使用 CTC 损失进行端到端训练，并提供基于 Streamlit 的网页演示，支持图片上传和摄像头拍摄。

最终版本采用 300 字封闭字表（包含签名人姓名、常用字和“签名”等字），早期 100 字版本作为对比实验保留。字表大小可通过环境变量 `SIG_VOCAB_SIZE` 调整，当前候选字池约 500 字。

本仓库包含代码、说明、合成数据生成脚本以及最终微调模型权重；不包含真实签名图片、报告及演示视频。代码中的签名人姓名和学号默认为占位符，可通过环境变量配置；仓库内模型权重对应的字表包含签名人姓名“吴汉鸣”。

### 1.1 快速验证（无需训练）

1. 在仓库页面点击 **Code → Download ZIP** 下载代码并解压。
2. 安装依赖：`pip install -r requirements.txt`。
3. 运行 `python -m streamlit run app.py`，浏览器打开 `http://127.0.0.1:8501`。
4. 在白纸上用黑笔手写“吴汉鸣”，拍照或扫描后在网页中上传（也可直接用摄像头拍摄）。
5. 页面会显示识别出的文字；侧边栏默认模型为 `runs/transformer_real_300/best.pt`，展开字表可查看 300 个字。

说明：该模型只做签名文本识别，不判断签名是否由本人书写，也不是签名真伪验证系统。模型在 32 张本人签名上微调过，其他书写人的笔迹属于新风格，识别结果只作为定性验证；需要定量结果可运行第 8 节的合成测试命令。运行仓库自带模型时不需要修改 `config.py` 或设置环境变量。

## 2. 方法概述

- **合成数据预训练**：使用 9 种本机中文字体生成 2～4 字的签名图，加入字号、笔画粗细、旋转、斜切、模糊和噪声等随机扰动。
- **模型**：5 个卷积块提取笔画特征；3 层 Transformer 编码器建模整行上下文；每个位置输出字表类别的分数；CTC 损失训练，贪心解码得到文字。
- **对照模型**：CNN + 双向 LSTM + CTC（CRNN），用于 100 字版本的对比实验。
- **真实签名微调**：使用 32 张扫描的本人签名，在合成数据模型基础上做 5 折交叉验证，并对训练折中的真实签名做在线随机增强。
- **系统演示**：Streamlit 网页应用，显示 32×128 预处理结果和识别文字，可切换模型并查看当前字表。

## 3. 数据集与预处理

### 3.1 合成数据

使用华文行楷、华文楷体、方正舒体、方正姚体、楷体、隶书、华文隶书、华文新魏、仿宋共 9 种字体生成合成签名。每条样本从当前字表随机取 2～4 个字，约 22% 的样本直接取姓名相关字符串。

| 版本 | 字表 | 训练集 | 验证集 | 测试集 |
|---|---|---|---|---|
| 100 字版本 | 100 | 20000 | 2000 | 1000 |
| 300 字版本 | 300 | 30000 | 3000 | 1000 |

### 3.2 真实签名数据

本人签名写在 A4 白纸上，共 32 个，扫描为 PDF 后按行列投影和连通域自动切分成单张图片，标签均为签名人姓名。真实签名只用于微调和评估，不参与合成数据的训练、验证或测试。

预处理流程：转灰度 → 必要时自动反色 → Otsu 阈值二值化 → 按墨迹外接框裁剪 → 缩放到 32×128 → 反色为“墨迹亮、背景暗”。

真实数据采用 5 折交叉验证，每折留 6 或 7 张作为测试。微调时对训练折做在线随机增强：旋转 ±4°、缩放 0.9～1.1、斜切 ±0.06、随机加粗/变细、轻微模糊和亮度扰动；测试折不做增强。

## 4. 模型结构

输入为 1×32×128 灰度图：

1. 5 个卷积块（3×3 卷积 + BatchNorm + ReLU + 最大池化），得到 32 个位置、每个位置 256 维的特征；
2. 线性层降到 192 维，加可学习位置编码；
3. 3 层 Transformer 编码器，4 个注意力头，前馈层 512 维，GELU，pre-norm，dropout 0.1；
4. LayerNorm + 线性层输出 301 类（300 个字 + 1 个空白符）；
5. CTC 损失训练，贪心解码得到文字。

300 字版本参数量 1.92M；100 字版本参数量 1.88M；CRNN 对照模型参数量 1.57M。

## 5. 训练设置

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop，8 GB |
| 软件 | Python 3.13.9，PyTorch 2.14.1+cu126，NumPy 2.3.5，Pillow 12.0.0，Streamlit 1.51.0 |
| 合成预训练 | 30 轮，batch 64，学习率 1e-3，AdamW，余弦退火，梯度裁剪 5.0 |
| 真实微调 | 10 轮，batch 32，学习率 2e-4，AdamW，真实样本采样权重 40，在线数据增强 |

评价指标：整串准确率（整串完全一致才算正确）和单字准确率（1 − 总编辑距离 / 真值总字数）。

## 6. 实验结果

| 实验设置 | 字表 | 测试数据 | 整串准确率 | 单字准确率 |
|---|---|---|---|---|
| Transformer（合成预训练） | 100 | 合成测试集 | 99.10% | 99.64% |
| CRNN（合成预训练） | 100 | 合成测试集 | 98.30% | 99.39% |
| Transformer（合成预训练） | 300 | 合成测试集 | 98.10% | 99.12% |
| Transformer（未微调） | 100 | 本人签名（32 张） | 0.00% | 39.58% |
| Transformer（未微调） | 300 | 本人签名（32 张） | 12.50% | 37.50% |
| Transformer（5 折微调） | 100 | 本人签名（32 张） | 100.00% | 100.00% |
| Transformer（5 折微调，不加增强） | 300 | 本人签名（32 张） | 97.14% | 99.05% |
| Transformer（5 折微调，加增强） | 300 | 本人签名（32 张） | 100.00% | 100.00% |
| Transformer（最终模型，加增强） | 300 | 合成测试集 | 98.30% | 99.26% |

说明：

- 上表中 300 字版本微调后的 97.14% / 99.05% 为 5 折测试集准确率的平均值；合并 32 张后，整串正确 31 张。
- 加增强后 5 折 32 张全部正确。
- 真实签名仅有 32 张，且来自同一人、同一姓名、同一张纸，上述结果不能直接外推到其他书写人或任意中文签名。
- 合成测试集上的准确率不代表真实手写签名上的准确率。

## 7. 文件说明

| 文件 | 作用 |
|---|---|
| `config.py` | 字表、路径、图像尺寸、字体列表 |
| `preprocess.py` | 灰度化、二值化、裁剪、缩放与反色 |
| `gen_data.py` | 合成签名数据生成与随机扰动 |
| `dataset.py` | 合成数据和真实签名数据读取、真实签名增强 |
| `model.py` | Transformer 识别模型、CRNN 对照、CTC 解码、编辑距离 |
| `train.py` | 训练、验证、测试 |
| `evaluate.py` | 模型评测 |
| `finetune.py` | 真实签名微调与 5 折交叉验证 |
| `prepare_real.py` | 真实签名图片批量登记 |
| `app.py` | Streamlit 网页演示 |
| `make_figures.py` | 训练曲线、模型结构图、模型对比图 |
| `make_results_figs.py` | 真实签名示例和微调前后对比图 |

## 8. 运行方法

安装依赖：

```powershell
pip install -r requirements.txt
```

以下环境变量用于从零生成合成数据和训练模型；如果只是运行仓库里的模型做验证，可以跳过这一步：

```powershell
$env:SIGNER_NAME = "你的名字"
$env:SIGNER_ID = "你的学号"
```

生成 300 字合成数据并训练：

```powershell
python gen_data.py --train 30000 --val 3000 --test 1000 --out data/synth_300
python train.py --model transformer --epochs 30 --out runs/transformer_v1_300
```

准备真实签名并微调：

```powershell
# 将签名图片放入 data/real/raw/，运行以下命令生成 data/real/labels.csv
python prepare_real.py

python finetune.py --checkpoint runs/transformer_v1_300/best.pt --folds 5 --out runs/transformer_real_300
```

启动网页演示：

```powershell
python -m streamlit run app.py
```

浏览器打开 `http://127.0.0.1:8501`。

如需复现 100 字版本与 CRNN 对照，设置 `$env:SIG_VOCAB_SIZE = "100"`，并使用 `data/synth`（`--train 20000 --val 2000 --test 1000`）：

```powershell
python train.py --model crnn --epochs 30 --out runs/crnn_v1
```

### 模型权重

仓库中的 `runs/transformer_real_300/best.pt`（约 7.3 MB）是由 300 字合成预训练模型在 32 张真实签名上微调（含数据增强）得到的最终模型。模型权重中保存了它自己的 300 字字表，`app.py` 会读取该字表，因此运行时不需要修改 `config.py`。下载仓库后可直接运行：

```powershell
python -m streamlit run app.py
```

上传签名图片或使用摄像头拍摄即可查看识别结果。该模型仅用于识别签名文字，不判断签名人身份。

## 9. 隐私与代码说明

- 本仓库包含代码、说明、合成数据生成脚本和最终微调模型权重，不包含真实签名图片、报告和演示视频。
- 代码由项目作者编写，未复制现成项目；使用的公开库为 PyTorch、Pillow、NumPy、Matplotlib 和 Streamlit。
- 模型仅用于识别签名文本，不用于判断签名真伪（签名验证是另一个任务）。
- 仅凭本仓库可复现合成数据实验；如需复现报告中的真实签名 5 折交叉验证数值，需要提供 32 张真实签名数据（不公开）。

## 10. 局限与后续工作

- 当前为 300 字封闭字表，字表外的字不会输出；
- 真实签名样本只有 32 张，且均来自同一人、同一姓名；
- 300 字版本尚未训练 CRNN 对照模型；
- 预处理面向白底黑字的单张签名，复杂背景或严重倾斜的照片可能需要额外处理；
- 当前解码使用贪心搜索，后续可尝试 beam search 或语言模型后处理。

## 11. 参考文献

1. Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need. NeurIPS, 2017.
2. Shi B, Bai X, Yao C. An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition. IEEE TPAMI, 2017.
3. Graves A, Fernández S, Gomez F, et al. Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks. ICML, 2006.
4. Dosovitskiy A, Beyer L, Kolesnikov A, et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR, 2021.
5. PyTorch 官方文档、Streamlit 官方文档。
