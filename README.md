# 中文手写签名识别（Transformer + CTC）

深度学习实践大作业（进阶题 3）的代码：输入一张手写中文签名图片，识别签名中的文字。

## 说明

- 这是公开代码版本。**姓名、学号已经用占位符代替**；真实签名图片、微调后的模型权重、报告和演示视频都不在这个仓库里。
- 模型：卷积网络提取局部笔画特征 → Transformer 编码器建模整行上下文 → CTC 输出文字；另带一个 CNN + BiLSTM + CTC（CRNN）对照模型。
- 字表默认 300 个字，可通过环境变量 `SIG_VOCAB_SIZE` 改成 100、300、500 等（候选字池约 500 字）。改字表后需要重新生成数据、重新训练。
- 跑自己的数据时，用环境变量填自己的名字，例如 PowerShell 下：

  ```powershell
  $env:SIGNER_NAME = "你的名字"
  $env:SIGNER_ID = "你的学号"
  ```

  也可以直接改 `config.py` 里的 `STUDENT_NAME`、`STUDENT_ID`；公开版本的当前值是占位符。

## 目录

| 文件 | 作用 |
|---|---|
| `config.py` | 字表、路径、图像尺寸、字体列表 |
| `preprocess.py` | 转灰度、二值化、按墨迹裁剪、缩放到 32×128 |
| `gen_data.py` | 用中文字体生成合成签名数据，并做随机扰动 |
| `dataset.py` | 读取合成数据（npz）和真实签名（图片 + labels.csv） |
| `model.py` | Transformer 识别模型、CRNN 对照、CTC 解码、编辑距离 |
| `train.py` | 训练、验证、测试 |
| `evaluate.py` | 加载权重单独评测 |
| `finetune.py` | 用少量真实签名微调（可 5 折交叉验证） |
| `prepare_real.py` | 把 `data/real/raw/` 的图片批量登记到 `labels.csv` |
| `app.py` | Streamlit 网页演示（上传图片 / 摄像头） |
| `make_figures.py` | 画训练曲线、模型结构图、模型对比图 |
| `make_results_figs.py` | 画真实签名示例、微调前后对比图 |

## 快速开始

在项目目录下运行（Windows，Python 3.13；需要安装 `requirements.txt` 里的包）：

```powershell
pip install -r requirements.txt
python gen_data.py --train 30000 --val 3000 --test 1000 --out data/synth_300
python train.py --model transformer --epochs 30 --out runs/transformer_v1_300
```

真实签名（用自己的图片）：

1. 把签名图片放进 `data/real/raw/`，文件名随意（`001.jpg`、`002.jpg`……）。
2. 如果写的都是同一个名字，直接运行（`--text` 改成你写的名字；这个名字要在字表里）：

   ```powershell
   python prepare_real.py --text 你的名字
   ```

3. 微调（5 折交叉验证 + 用全部真实数据训最终模型）：

   ```powershell
   python finetune.py --checkpoint runs/transformer_v1_300/best.pt --folds 5 --out runs/transformer_real_300
   ```

   真实签名微调默认开启在线随机增强（旋转、缩放、斜切、笔画粗细、轻微模糊和亮度变化）；
   想关掉可以加 `--no-augment`。

4. 启动网页演示：

   ```powershell
   python -m streamlit run app.py
   ```

   浏览器打开 `http://127.0.0.1:8501`。侧边栏会自动列出与当前字表匹配的模型。

100 字版本需要先设置 `$env:SIG_VOCAB_SIZE = "100"`，并用 `data/synth`（`--train 20000 --val 2000 --test 1000`）；CRNN 对照命令：

```powershell
python train.py --model crnn --epochs 30 --out runs/crnn_v1
```

## 真实签名数据与隐私

- 真实签名图片只放在本地 `data/real/raw/`，**不要提交到仓库**（`.gitignore` 已经排除了 `data/real/raw/` 和 `data/real/labels.csv`）。
- 微调后的模型权重在 `runs/` 下，默认也不提交。
- 公开仓库只保留代码、说明和合成数据生成脚本。

## 参考

- Vaswani et al., Attention Is All You Need, NeurIPS 2017.
- Shi, Bai, Yao, An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition, IEEE TPAMI 2017.
- Graves et al., Connectionist Temporal Classification, ICML 2006.
- Dosovitskiy et al., An Image is Worth 16x16 Words, ICLR 2021.
- PyTorch、Pillow、NumPy、Matplotlib、Streamlit 官方文档。
