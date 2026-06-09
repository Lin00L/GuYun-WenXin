import os
import re
import torch
import torch.nn as nn
import bitsandbytes as bnb
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import (
    BartForConditionalGeneration,
    AutoTokenizer,
    BartConfig,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    set_seed
)


# ==========================================
# 1. 项目配置 (Configuration)
# ==========================================
class ProjectConfig:
    # 基础信息
    MODEL_NAME = "model"  # 确保这里是正确的模型ID
    TRAIN_FILE = "jsondata/train.jsonl"
    VAL_FILE = "jsondata/val.jsonl"
    OUTPUT_DIR = "./bart_classical_final_optimized"
    SEED = 916

    # 长度控制
    MAX_SOURCE_LENGTH = 128
    MAX_TARGET_LENGTH = 128

    # 显存策略: 8-bit AdamW + FP16 + Checkpointing
    PER_DEVICE_BATCH_SIZE = 32
    GRADIENT_ACCUMULATION = 2  # Effective Batch Size = 64

    # LLRD 分层学习率参数
    PEAK_LR = 5e-5  # 顶层学习率 (Decoder Head)
    LLRD_DECAY = 0.93  # 逐层衰减

    # 强正则化策略
    WEIGHT_DECAY = 0.01  # 权重衰减
    LABEL_SMOOTHING = 0.1
    DROPOUT_RATE = 0.12

    # 训练控制
    WARMUP_RATIO = 0.1
    NUM_EPOCHS = 10  # 14w 数据，10轮通常能收敛


config = ProjectConfig()

# 固定随机种子
set_seed(config.SEED)


# ==========================================
# 2. 自定义 Trainer (仅保留 LLRD + 8-bit)
# ==========================================
class CustomTrainer(Seq2SeqTrainer):
    def create_optimizer(self):
        """
        初始化 8-bit AdamW 优化器，并应用 LLRD (层级学习率衰减)。
        """
        model = self.model
        peak_lr = config.PEAK_LR
        decay_factor = config.LLRD_DECAY
        weight_decay = self.args.weight_decay

        # BART-Base (6 Enc + 6 Dec) 层级映射
        # Depth 13: LM Head (输出层)
        # Depth 7-12: Decoder Layers
        # Depth 1-6: Encoder Layers
        # Depth 0: Embeddings
        MAX_DEPTH = 13

        def get_depth(name):
            if "lm_head" in name:
                return 13
            elif "decoder.layers" in name:
                # decoder.layers.X -> 7 + X
                layer_num = int(re.search(r"decoder\.layers\.(\d+)", name).group(1))
                return 7 + layer_num
            elif "encoder.layers" in name:
                # encoder.layers.X -> 1 + X
                layer_num = int(re.search(r"encoder\.layers\.(\d+)", name).group(1))
                return 1 + layer_num
            elif "shared" in name or "embed" in name:
                return 0
            return 0

            # 过滤不需要 Weight Decay 的参数 (Bias, LayerNorm)

        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]

        # 参数分组
        groups = {}

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            # 计算当前层的 LR
            depth = get_depth(name)
            layer_lr = peak_lr * (decay_factor ** (MAX_DEPTH - depth))

            # 决定 WD
            wd = weight_decay if not any(nd in name for nd in no_decay) else 0.0

            # 使用 (lr, wd) 元组作为 key 进行归类
            group_key = (layer_lr, wd)
            if group_key not in groups:
                groups[group_key] = []
            groups[group_key].append(param)

        # 转换为 Optimizer 需要的格式
        optimizer_grouped_parameters = []
        for (lr, wd), params in groups.items():
            optimizer_grouped_parameters.append({
                "params": params, "lr": lr, "weight_decay": wd
            })

        print(f"\n>>> LLRD 优化器就绪: 共 {len(groups)} 个参数组")
        print(f"    Top Layer LR: {peak_lr:.2e}")
        print(f"    Bottom Layer LR: {peak_lr * (decay_factor ** MAX_DEPTH):.2e}")

        # 使用 bitsandbytes 的 8-bit AdamW
        self.optimizer = bnb.optim.AdamW8bit(
            optimizer_grouped_parameters,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
        )
        return self.optimizer

    # 注意：删除了 compute_loss，Trainer 会自动使用默认的 CrossEntropyLoss (含 Label Smoothing)


# ==========================================
# 3. 辅助函数
# ==========================================
def preprocess_function(examples, tokenizer):
    inputs = examples["source"]
    targets = examples["target"]

    model_inputs = tokenizer(
        inputs,
        max_length=config.MAX_SOURCE_LENGTH,
        padding=False,
        truncation=True
    )

    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets,
            max_length=config.MAX_TARGET_LENGTH,
            padding=False,
            truncation=True
        )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def plot_loss_curve(log_history):
    train_steps, train_loss = [], []
    eval_steps, eval_loss = [], []
    for entry in log_history:
        if 'loss' in entry and 'step' in entry:
            train_steps.append(entry['step'])
            train_loss.append(entry['loss'])
        if 'eval_loss' in entry and 'step' in entry:
            eval_steps.append(entry['step'])
            eval_loss.append(entry['eval_loss'])

    plt.figure(figsize=(10, 6))
    plt.plot(train_steps, train_loss, label='Training Loss', alpha=0.6)
    if eval_steps:
        plt.plot(eval_steps, eval_loss, label='Validation Loss', marker='o', color='red')
    plt.title('Training Dynamics (LLRD + 8bit Adam)')
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--')
    plt.savefig(os.path.join(config.OUTPUT_DIR, "loss_curve.png"))
    print(f"Loss 曲线已保存至 {config.OUTPUT_DIR}")


# ==========================================
# 4. 主程序
# ==========================================
def main():
    # A. 环境检测
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # B. 加载资源
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    dataset = load_dataset("json", data_files={"train": config.TRAIN_FILE, "validation": config.VAL_FILE})

    tokenized_datasets = dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names
    )

    # C. 模型配置注入 (关键步骤)
    print("Initializing Model...")
    bart_config = BartConfig.from_pretrained(config.MODEL_NAME)

    # 1. 注入正则化参数
    bart_config.dropout = config.DROPOUT_RATE
    bart_config.attention_dropout = config.DROPOUT_RATE
    bart_config.activation_dropout = config.DROPOUT_RATE

    # 2. [关键优化] 注入生成/推理参数
    # 这将确保模型保存后，推理时不需要手动指定参数，直接 model.generate() 即可获得最佳效果
    # 同时也防止了“长度坍塌”问题
    bart_config.max_length = config.MAX_TARGET_LENGTH
    bart_config.min_length = 5  # 防止生成空串
    bart_config.no_repeat_ngram_size = 3  # 防止复读机
    bart_config.num_beams = 5  # 默认开启 Beam Search
    bart_config.length_penalty = 1.2  # >1.0 鼓励稍长的句子，对抗坍塌
    bart_config.early_stopping = True

    model = BartForConditionalGeneration.from_pretrained(config.MODEL_NAME, config=bart_config)

    # 开启显存优化
    model.gradient_checkpointing_enable()

    # D. 训练参数
    args = Seq2SeqTrainingArguments(
        output_dir=config.OUTPUT_DIR,

        # 核心策略
        lr_scheduler_type="cosine",  # 余弦退火，收敛更好
        warmup_ratio=config.WARMUP_RATIO,
        learning_rate=config.PEAK_LR,  # 此处值会被 CustomTrainer 覆盖，仅作占位
        weight_decay=config.WEIGHT_DECAY,
        label_smoothing_factor=config.LABEL_SMOOTHING,

        # 显存与批次
        per_device_train_batch_size=config.PER_DEVICE_BATCH_SIZE,
        per_device_eval_batch_size=config.PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION,
        fp16=True,

        # 流程控制
        num_train_epochs=config.NUM_EPOCHS,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=20,
        save_total_limit=10,
        load_best_model_at_end=True,  # 即使跑10轮，也保留验证集Loss最低的那个
        metric_for_best_model="eval_loss",
        predict_with_generate=False,  # 训练期间只看Loss，不生成，提速
        optim="adamw_hf",  # 占位，会被 create_optimizer 覆盖
    )

    # E. 初始化与训练
    trainer = CustomTrainer(
        model=model,
        args=args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        tokenizer=tokenizer,
    )

    print(">>> 开始训练 <<<")
    trainer.train()

    # F. 保存
    print("Saving model...")
    trainer.save_model()
    tokenizer.save_pretrained(config.OUTPUT_DIR)

    plot_loss_curve(trainer.state.log_history)
    print("Done. 模型与配置已保存。")


if __name__ == "__main__":
    main()