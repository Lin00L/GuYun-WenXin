import torch
import os
from tqdm import tqdm
from datasets import load_dataset
from transformers import BartForConditionalGeneration, AutoTokenizer
import evaluate
import sacrebleu

# 配置区域
class EvalConfig:
    # 模型路径
    MODEL_PATH = r"D:/360MoveData/Users/Q/Desktop/QIMOxxq/Qimo5/oldtext/bart_classical_chinese_finetuned"

    # 测试数据路径 (使用验证集或测试集)
    TEST_FILE = "jsondata/val.jsonl"

    # 推理参数
    BATCH_SIZE = 32
    MAX_SOURCE_LENGTH = 128
    MAX_TARGET_LENGTH = 128
    BEAM_SIZE = 8

    # 设备检测
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


config = EvalConfig()

# 核心逻辑
def load_resources():
    """加载模型与分词器"""
    print(f"正在从 {config.MODEL_PATH} 加载模型...")

    # 1. 使用 AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_PATH)

    # 2. 加载模型
    model = BartForConditionalGeneration.from_pretrained(config.MODEL_PATH)
    model.to(config.DEVICE)
    model.eval()

    # 显存优化
    if config.DEVICE == "cuda":
        model.half()  # FP16

    return tokenizer, model


def generate_batch(model, tokenizer, dataset):
    """执行批量推理"""
    inputs = dataset["source"][:11]
    references = dataset["target"][:11]
    predictions = []

    print(f"开始推理评估，共 {len(inputs)} 条样本...")

    # 分批处理
    for i in tqdm(range(0, len(inputs), config.BATCH_SIZE), desc="Translating"):
        batch_src = inputs[i: i + config.BATCH_SIZE]

        # 编码
        model_inputs = tokenizer(
            batch_src,
            max_length=config.MAX_SOURCE_LENGTH,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(config.DEVICE)

        # 生成
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=model_inputs["input_ids"],
                attention_mask=model_inputs["attention_mask"],
                max_length=config.MAX_TARGET_LENGTH,
                num_beams=config.BEAM_SIZE,
                no_repeat_ngram_size=3,
                length_penalty=1.0
            )

        # 解码
        batch_preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        # 去除中文语境下的空格
        batch_preds = [p.strip().replace(" ", "") for p in batch_preds]
        predictions.extend(batch_preds)

    return predictions, references


def compute_metrics_fast(predictions, references):
    """
    计算权威指标 (使用 sacrebleu 库直接计算)
    """
    print("\n>>> 正在计算统计指标 (SacreBLEU / ROUGE / ChrF) <<<")

    # 1. SacreBLEU (标准评估)
    # 【修正】: formatted_refs 应该是一个列表，其中包含一个完整的参考列表
    # 正确结构: [['ref1', 'ref2', ...]]
    formatted_refs = [references]

    bleu = sacrebleu.corpus_bleu(
        predictions,
        formatted_refs,
        tokenize='zh'  # 中文分词
    )

    # 2. ChrF++ (直接使用 sacrebleu 库)
    chrf = sacrebleu.corpus_chrf(
        predictions,
        formatted_refs,
        word_order=2  # 启用2-gram，即ChrF++
    )

    # 3. ROUGE-L (结构评估) - 这部分原本就是对的
    rouge = evaluate.load("rouge")
    rouge_res = rouge.compute(
        predictions=[" ".join(list(p)) for p in predictions],
        references=[" ".join(list(r)) for r in references],
        tokenizer=lambda x: x.split()
    )

    return {
        "BLEU": round(bleu.score, 2),
        "ChrF": round(chrf.score, 2),
        "ROUGE-L": round(rouge_res["rougeL"] * 100, 2)
    }

def print_evaluation_report(metrics):
    """打印详细的评分标准对照表"""
    bleu = metrics["BLEU"]
    chrf = metrics["ChrF"]

    print("\n" + "=" * 50)
    print("             MODEL EVALUATION REPORT             ")
    print("=" * 50)
    print(f"{'Metric':<15} | {'Score':<10} | {'Interpretation'}")
    print("-" * 50)
    print(f"{'SacreBLEU':<15} | {bleu:<10} | 衡量整体词汇重合度")
    print(f"{'ChrF++':<15} | {chrf:<10} | 衡量字符级细节准确度 (推荐)")
    print(f"{'ROUGE-L':<15} | {metrics['ROUGE-L']:<10} | 衡量句子结构完整性")
    print("=" * 50)

def main():
    # 1. 加载数据
    if not os.path.exists(config.TEST_FILE):
        print(f"错误: 找不到测试文件 {config.TEST_FILE}")
        return
    dataset = load_dataset("json", data_files={"test": config.TEST_FILE})["test"]

    # 2. 加载模型
    try:
        tokenizer, model = load_resources()
    except OSError:
        print(f"错误: 找不到模型路径 {config.MODEL_PATH}，请检查是否训练完成。")
        return

    # 3. 生成翻译
    preds, refs = generate_batch(model, tokenizer, dataset)

    # 4. 打印样本
    print("\n=== 随机样本抽查 (Check) ===")
    for i in range(min(3, len(preds))):
        print(f"原文: {dataset['source'][i]}")
        print(f"参考: {refs[i]}")
        print(f"生成: {preds[i]}")
        print("-" * 30)

    # 5. 计算并展示结果
    metrics = compute_metrics_fast(preds, refs)
    print_evaluation_report(metrics)


if __name__ == "__main__":
    main()

