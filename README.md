<div align="center">

<img src="imgs/banner.png" alt="古韵·文心" width="800"/>

# 古韵 · 文心

**基于 BART 的白话文 → 文言文风格迁移系统**

<p>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch" />
  <img src="https://img.shields.io/badge/Transformers-4.x-FF9800?style=flat-square&logo=huggingface" />
  <img src="https://img.shields.io/badge/Model-BART%20Base-4CAF50?style=flat-square" />
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python" />
</p>

将现代白话文自动转换为文言文风格的智能文本迁移工具，支持多种文风选择。

</div>

---

## 项目简介

"古韵·文心"是一个基于 **BART（Bidirectional and Auto-Regressive Transformers）** 序列到序列模型的中文文本风格迁移系统。系统通过在大规模文言文-现代文平行语料上进行微调训练，实现将输入的现代白话文自动转换为具有文言文韵味的输出文本。

系统支持多种转换风格（如简洁诗意、现代白话文等），并采用 **Beam Search** 解码策略提升生成质量。

## 效果展示

<div align="center">

### 初始界面

<img src="imgs/screenshot_03.png" alt="初始界面" width="750"/>

### 风格一：简洁诗意创新

| 输入（今人俗语） | 输出（古韵雅言） |
|:---:|:---:|
| <img src="imgs/screenshot_01.png" alt="诗意风格示例1" width="360"/> | <img src="imgs/screenshot_05.png" alt="诗意风格示例2" width="360"/> |

### 风格二：现代白话文

| 示例 1 | 示例 2 |
|:---:|:---:|
| <img src="imgs/screenshot_04.png" alt="白话文风格示例1" width="360"/> | <img src="imgs/screenshot_06.png" alt="白话文风格示例2" width="360"/> |

</div>

## 技术架构

<img src="imgs/architecture.png" alt="技术架构" width="750"/>

### 整体流程

```
原始古籍语料 → 数据清洗与对齐 → JSONL训练集 → BART微调训练 → Beam Search推理 → 前端展示
```

### 核心技术栈

| 模块 | 技术 |
|------|------|
| 基座模型 | BART-Base-Chinese (fnlp/bart-base-chinese) |
| 训练框架 | HuggingFace Transformers + Seq2SeqTrainer |
| 优化器 | 8-bit AdamW (bitsandbytes) + LLRD 分层学习率衰减 |
| 精度策略 | FP16 混合精度 + Gradient Checkpointing |
| 正则化 | Label Smoothing (0.1) + Weight Decay + No Repeat Ngram |
| 解码策略 | Beam Search (beam_size=5~15) + Length Penalty |
| 分词器 | BertTokenizer |
| 评估指标 | BLEU / ROUGE / TER / Character-level BLEU |

## 目录说明

```
Core/
├── README.md              # 项目说明文档（本文件）
├── requirements.txt        # Python 依赖清单（含安装说明）
│
├── interface.py            # 核心推理模块 - ClassicalTranslator 翻译器类
├── NowToOld.py             # 模型训练脚本 - BART 微调训练 + LLRD 优化
├── eval.py                 # 模型评估脚本 - BLEU/ROUGE 指标计算
├── duoeval.py              # 多模型对比评估 - 加权指标综合排名
├── make_data_json.py       # 数据预处理 - 古籍双语语料清洗与 JSONL 构建
├── gg.py                   # 辅助工具 - Token 长度分布统计
│
└── imgs/                   # 图片资源目录
    ├── banner.png           # 项目展示封面图
    ├── architecture.png     # 技术架构示意图
    └── screenshot_01~06.png # 运行效果截图
```

## 环境依赖

项目依赖以下第三方工具包，各包的用途及使用模块如下：

### 依赖总览

| 工具包 | 版本要求 | 用途说明 | 使用模块 |
|--------|:--------:|---------|---------|
| **torch** | >=2.0.0 | PyTorch 深度学习框架，提供张量运算、自动求导、模型定义与训练推理的完整基础设施 | interface.py, NowToOld.py, eval.py, duoeval.py |
| **transformers** | >=4.30.0 | HuggingFace Transformers 库，提供 BART 模型（BartForConditionalGeneration）、分词器（BertTokenizer/AutoTokenizer）、Seq2SeqTrainer 训练器等核心组件 | interface.py, NowToOld.py, eval.py, duoeval.py, gg.py |
| **datasets** | >=2.14.0 | HuggingFace Datasets 库，用于高效加载和处理大规模 JSONL/CSV 格式的训练数据集，支持内存映射和流式读取 | NowToOld.py, eval.py, duoeval.py, gg.py |
| **bitsandbytes** | >=0.41.0 | 8-bit 优化器库，提供 AdamW8bit 实现，将优化器状态量化为 8 位，可降低约 50% 的训练显存占用（仅支持 Linux/CUDA） | NowToOld.py |
| **evaluate** | >=0.4.0 | HuggingFace 评估库，提供 ROUGE、TER 等标准 NLP 评估指标的统一接口，与 sacrebleu 配合覆盖全部评估需求 | eval.py, duoeval.py |
| **sacrebleu** | >=2.3.0 | BLEU 评分标准实现，提供可复现的机器翻译评估，是 NLP 社区公认的翻译质量基准指标 | eval.py, duoeval.py |
| **tqdm** | >=4.65.0 | 进度条工具库，用于训练循环和批量推理过程的实时进度可视化显示 | eval.py, duoeval.py, make_data_json.py |
| **pandas** | >=2.0.0 | 数据分析与处理库，在多模型对比评估中用于汇总各 checkpoint 的评估指标并计算加权综合排名 | duoeval.py |
| **matplotlib** | >=3.7.0 | 数据可视化库，用于绘制训练过程中的损失曲线和学习率变化图 | NowToOld.py |
| **numpy** | >=1.24.0 | 科学计算库，提供高效的数值数组运算，用于 Token 长度分布统计与数值分析 | gg.py |

### 安装方式

**方式一：一键安装（推荐）**

```bash
pip install -r requirements.txt
```

**方式二：PyTorch 官方安装（建议根据 CUDA 版本选择）**

```bash
# 先安装 PyTorch（以 CUDA 12.1 为例）
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 再安装其余依赖
pip install transformers datasets bitsandbytes evaluate sacrebleu tqdm pandas matplotlib numpy
```

> **注意**：`bitsandbytes` 库目前仅支持 Linux/CUDA 环境。Windows 用户需将 NowToOld.py 中的 `optim_bitsandbytes` 替换为标准 `AdamW`（已内置 `bitsandbytes` 可用时自动检测，不可用时自动回退）。

### 模块-依赖关系图

```
                    torch
                   ╱    ╲
           transformers   datasets
           ╱    │    ╲       │    ╲
  interface  NowToOld eval/duoeval  gg.py
      │        │    │    │
      │        │    │    ├─ evaluate
      │        │    │    ├─ sacrebleu
      │        │    │    ├─ tqdm
      │        │    │    └─ pandas
      │        │    └─ tqdm
      │        ├─ bitsandbytes
      │        └─ matplotlib
      └────────────────── numpy
```

## 核心模块说明

### 1. ClassicalTranslator（`interface.py`）

核心翻译引擎类，封装了模型加载、文本拆分、推理生成的完整流程。

```python
from interface import ClassicalTranslator

# 初始化翻译器
translator = ClassicalTranslator(model_path="./model")

# 执行翻译
result = translator.translate("今天天气很好，阳光明媚。")
print(result)  # 输出文言文翻译
```

**依赖**：`torch`, `transformers`

**关键特性：**
- **智能文本拆分**：基于句末标点优先断句，自动合并过短片段，保持上下文完整性
- **FP16 推理优化**：GPU 环境自动开启半精度推理（RTX 4060 适配）
- **批量推理支持**：内部自动按 token 长度分批处理长文本
- **No Repeat Ngram**：防止生成文本出现重复内容

### 2. 模型训练（`NowToOld.py`）

基于 HuggingFace `Seq2SeqTrainer` 的自定义训练流程，核心优化策略包括：

**依赖**：`torch`, `transformers`, `datasets`, `bitsandbytes`, `matplotlib`

- **LLRD（Layer-wise Learning Rate Decay）**：按模型层级（Embedding → Encoder → Decoder → LM Head）逐层衰减学习率，衰减因子 0.93
- **8-bit AdamW**：使用 `bitsandbytes` 库的 8-bit 优化器，大幅降低显存占用
- **Label Smoothing 0.1**：提升模型泛化能力
- **Effective Batch Size = 64**：Per-device batch 32 × Gradient Accumulation 2

### 3. 数据预处理（`make_data_json.py`）

从原始古籍双语语料中清洗并构建训练集。

**依赖**：`tqdm`

- 支持白名单过滤（仅保留指定书目的数据）
- 自动检测并剔除校勘记、OCR 乱码等脏数据
- 按字符长度过滤超长样本（max_seq_len=128）
- 自动划分训练集/验证集（支持自定义比例）
- 输出 JSONL 格式，字段为 `{"source": "现代文", "target": "古文"}`

### 4. 单模型评估（`eval.py`）

计算 BLEU、ROUGE、TER 等指标，评估单个 checkpoint 的翻译质量。

**依赖**：`torch`, `transformers`, `datasets`, `evaluate`, `sacrebleu`, `tqdm`

### 5. 多模型对比评估（`duoeval.py`）

支持多 checkpoint 对比评估，加权综合排名，输出 Best Model 推荐。

**依赖**：`torch`, `transformers`, `datasets`, `evaluate`, `sacrebleu`, `tqdm`, `pandas`

### 6. Token 统计工具（`gg.py`）

分析数据集中 Token 长度分布，辅助确定 max_seq_len 等超参数。

**依赖**：`numpy`, `datasets`, `transformers`

## 训练数据

模型训练数据来自 [Classical-Modern 平行语料库](https://github.com/NiuTrans/Classical-Modern)，涵盖 97 本古籍著作，共计约 **97 万** 句对。主要来源包括：

- 论语、孟子、庄子、荀子、韩非子
- 史记、汉书、资治通鉴、三国志
- 世说新语、搜神记、太平广记
- 文心雕龙、水经注、菜根谭
- 三十六计、战国策 等

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 推理使用

```python
from interface import ClassicalTranslator

translator = ClassicalTranslator(model_path="path/to/your/model")

# 单句翻译
result = translator.translate("远处的山在云雾中若隐若现，近处的小河缓缓流淌。")
print(result)

# 批量翻译
texts = ["今天阳光明媚。", "春天来了，万物复苏。"]
for text in texts:
    print(translator.translate(text))
```

### 3. 模型训练

```bash
# Step 1: 数据预处理
python make_data_json.py

# Step 2: 开始训练
python NowToOld.py

# Step 3: 单模型评估
python eval.py

# Step 4: 多模型对比（可选）
python duoeval.py
```

## 模型配置

| 超参数 | 值 |
|--------|-----|
| 基座模型 | fnlp/bart-base-chinese |
| Peak Learning Rate | 5e-5 |
| LLRD Decay Factor | 0.93 |
| Batch Size (per device) | 32 |
| Gradient Accumulation | 2 |
| Effective Batch Size | 64 |
| Weight Decay | 0.01 |
| Label Smoothing | 0.1 |
| Dropout | 0.12 |
| Max Source Length | 128 |
| Max Target Length | 128 |
| Epochs | 10 |
| Warmup Ratio | 0.1 |
| Beam Size (推理) | 5~15 |
| No Repeat Ngram | 3 |

## 作者

**邱齐乐** — 3233022227

---

<div align="center">

**古韵·文心** — 以现代之笔，续千年文脉

</div>
