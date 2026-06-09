import numpy as np
from datasets import load_dataset
from transformers import BertTokenizer

# 配置类（最小化版本，仅包含必要字段）
class ProjectConfig:
    MODEL_NAME = "model"  # 模型路径
    TRAIN_FILE = "jsondata/train.jsonl"  # 训练数据路径

config = ProjectConfig()

# 加载分词器
tokenizer = BertTokenizer.from_pretrained(config.MODEL_NAME)

# 加载训练数据集
dataset = load_dataset("json", data_files={"train": config.TRAIN_FILE})

# 计算source字段的token长度分布
sources = [len(tokenizer(text)["input_ids"]) for text in dataset["train"]["source"]]
# 计算target字段的token长度分布
targets = [len(tokenizer(text)["input_ids"]) for text in dataset["train"]["target"]]

# 输出95%分位长度
print(f"Source 95%分位长度: {np.percentile(sources, 95)}")
print(f"Target 95%分位长度: {np.percentile(targets, 95)}")
