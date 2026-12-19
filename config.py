# -*- coding: utf-8 -*-
"""项目配置：路径、字表、图像尺寸、字体列表。

公开版本用占位姓名；运行前可用环境变量 SIGNER_NAME / SIGNER_ID 填入自己的信息。
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REAL_DIR = DATA_DIR / "real"
RUNS_DIR = ROOT / "runs"
OUT_DIR = ROOT / "outputs"

IMG_H = 32
IMG_W = 128

# 公开仓库不写真实姓名和学号，默认是占位符。
STUDENT_ID = os.environ.get("SIGNER_ID", "（已隐去）")
STUDENT_NAME = os.environ.get("SIGNER_NAME", "张三")

# 先放签名人名字和“签名”，再补高频常用字。
_PRIORITY = STUDENT_NAME + "签名"
_FREQ = (
    "的一是不了人在有我他这中大来上国个到说们为子和你地出道也时年得就那要下以生会自着去之过"
    "家学对可她里后小么心多天而能好都然没日于起还发成事只作当想看文无开手十用主行方又如前所"
    "本见经头面公同三已老从动两长知民样现分将外但身些与高意进把法此实回二理美点月明其种声全"
    "工己话儿者向情部正名定女问力机给等几很业最间新什打便位因重被走电四第门相次东政海口使教"
    "西再平真听世气信北少关并内加化由却代军产入先山五太水万市眼体别处总才场师书比住员九笑性"
    "通目华报立马命张活难神数件安表原车白应路期叫死常提感金何更反合放做系计或司利受光王果亲"
    "界及今京务制解各任至清物台象记边共风战干接它许八特觉望直服毛林题建南度统色字请交爱让认"
    "算论百吃义科怎元社术结六功指思非流每青管夫连远资队跟带花快条院变联言权往展该领传近留红"
    "治决周保达办运武半候七必城父强步完革深区即求品士转量空甚众技轻程告江语英基派满式李息写"
    "呢识极令黄德收脸钱党倒未持取设始版双历越史商千片容研像找友孩站广改议形委早房音火际则首"
    "单据导影失拿网香似斯专石若兵弟谁校读志飞观争究包组造落视济喜离虽坐集编宝谈府拉黑且随格"
    "尽剑讲布杀微怕母调局根曾准团段终乐切级克精哪官示冷域熟"
)


def _dedupe(text: str) -> str:
    seen = set()
    out = []
    for ch in text:
        if ch not in seen:
            seen.add(ch)
            out.append(ch)
    return "".join(out)


# 默认 300 字；可用 SIG_VOCAB_SIZE 改成 100、500 等，改了之后要重新生成数据、重新训练。
VOCAB_SIZE = int(os.environ.get("SIG_VOCAB_SIZE", "300"))
VOCAB_CHARS = _dedupe(_PRIORITY + _FREQ)[:VOCAB_SIZE]
assert all(ch in VOCAB_CHARS for ch in STUDENT_NAME), "名字里的字必须在字表内"
assert len(VOCAB_CHARS) == VOCAB_SIZE, len(VOCAB_CHARS)

SYNTH_DIR = DATA_DIR / ("synth" if VOCAB_SIZE == 100 else f"synth_{VOCAB_SIZE}")

BLANK = 0
CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(VOCAB_CHARS)}
IDX_TO_CHAR = {i + 1: ch for i, ch in enumerate(VOCAB_CHARS)}
NUM_CLASSES = len(VOCAB_CHARS) + 1  # 含空白符

# 合成数据里重点练的字符串（这里只放名字和“签名”，不放具体个人信息）
TARGET_TEXTS = [STUDENT_NAME, "签名"]

# 本机可用的中文手写/书法风格字体
FONT_FILES = [
    "STXINGKA.TTF",   # 华文行楷
    "STKAITI.TTF",    # 华文楷体
    "FZSTK.TTF",      # 方正舒体
    "FZYTK.TTF",      # 方正姚体
    "SIMKAI.TTF",     # 楷体
    "SIMLI.TTF",      # 隶书
    "STLITI.TTF",     # 华文隶书
    "STXINWEI.TTF",   # 华文新魏
    "SIMFANG.TTF",    # 仿宋
]
