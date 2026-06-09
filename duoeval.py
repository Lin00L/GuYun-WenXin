import torch
import os
import random
from tqdm import tqdm
from datasets import load_dataset
from transformers import BartForConditionalGeneration, AutoTokenizer
import evaluate
import sacrebleu
import pandas as pd
from datetime import datetime


# 配置区域
class EvalConfig:
    # 多个模型路径列表
    MODEL_PATHS = [
        r"D:/360MoveData/Users/Q/Desktop/QIMOxxq/Qimo5/oldtext/bart_classical_chinese_finetuned",

    ]

    MODEL_NAMES = [
        "base",
        # "model2-name",
    ]

    # 测试数据路径
    TEST_FILE = "jsondata/val.jsonl"

    # 评估设置
    BATCH_SIZE = 32
    MAX_SOURCE_LENGTH = 128
    MAX_TARGET_LENGTH = 128
    BEAM_SIZE = 8

    # 采样设置（设为None使用全部数据）
    SAMPLE_SIZE = 111  # None表示使用全部数据，或设置具体数字如100

    # 设备检测
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # 随机种子
    RANDOM_SEED = 8916


config = EvalConfig()

# 设置随机种子
random.seed(config.RANDOM_SEED)
torch.manual_seed(config.RANDOM_SEED)


def load_resources(model_path):
    """加载模型与分词器 - 与eval.py完全一致"""
    print(f"正在从 {model_path} 加载模型...")

    # 1. 使用 AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # 2. 加载模型
    model = BartForConditionalGeneration.from_pretrained(model_path)
    model.to(config.DEVICE)
    model.eval()

    # 显存优化
    if config.DEVICE == "cuda":
        model.half()  # FP16

    return tokenizer, model


def generate_batch(model, tokenizer, sources):
    """执行批量推理 - 与eval.py完全一致"""
    predictions = []
    inputs = sources  # 直接使用传入的源文本列表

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

    return predictions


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


def sample_dataset(dataset, sample_size):
    """从数据集中随机抽取指定数量的样本"""
    if sample_size is None or len(dataset) <= sample_size:
        print(f"使用完整数据集进行评估，共 {len(dataset)} 条样本")
        return dataset

    indices = random.sample(range(len(dataset)), sample_size)
    sampled_dataset = dataset.select(indices)
    print(f"已从数据集中随机抽取 {sample_size} 个样本进行评估")
    return sampled_dataset


def print_evaluation_report(metrics, model_name):
    """打印单个模型的详细评分报告 - 与eval.py格式一致但包含模型名称"""
    bleu = metrics["BLEU"]
    chrf = metrics["ChrF"]

    print(f"\n{'=' * 60}")
    print(f" MODEL EVALUATION REPORT: {model_name} ")
    print(f"{'=' * 60}")
    print(f"{'Metric':<15} | {'Score':<10} | {'Interpretation'}")
    print("-" * 60)
    print(f"{'SacreBLEU':<15} | {bleu:<10} | 衡量整体词汇重合度")
    print(f"{'ChrF++':<15} | {chrf:<10} | 衡量字符级细节准确度 (推荐)")
    print(f"{'ROUGE-L':<15} | {metrics['ROUGE-L']:<10} | 衡量句子结构完整性")
    print("=" * 60)


def generate_comparison_report(all_results):
    """生成多模型对比报告"""
    print(f"\n{'=' * 80}")
    print(f" MULTI-MODEL COMPARISON REPORT ({datetime.now().strftime('%Y-%m-%d %H:%M')})")
    print(f"{'=' * 80}")

    # 创建对比表格
    headers = ["Model", "BLEU", "ChrF++", "ROUGE-L"]
    rows = []

    for model_name, metrics in all_results.items():
        rows.append([
            model_name,
            metrics["BLEU"],
            metrics["ChrF"],
            metrics["ROUGE-L"]
        ])

    # 按BLEU分数排序
    rows.sort(key=lambda x: x[1], reverse=True)

    # 打印表格
    print(f"{'Model':<25} | {'BLEU':<8} | {'ChrF++':<8} | {'ROUGE-L':<8}")
    print("-" * 80)

    for i, row in enumerate(rows):
        rank_marker = "🏆" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else "  "
        print(f"{rank_marker} {row[0]:<23} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8}")

    print("=" * 80)

    # 保存结果到CSV
    results_df = pd.DataFrame(rows, columns=headers)
    csv_filename = f"model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    results_df.to_csv(csv_filename, index=False)
    print(f"\n完整结果已保存至: {csv_filename}")


def main():
    # 1. 加载数据
    if not os.path.exists(config.TEST_FILE):
        print(f"错误: 找不到测试文件 {config.TEST_FILE}")
        return

    dataset = load_dataset("json", data_files={"test": config.TEST_FILE})["test"]
    print(f"加载测试数据集完成，共 {len(dataset)} 条样本")

    # 2. 采样（如果需要）
    sampled_dataset = sample_dataset(dataset, config.SAMPLE_SIZE)
    inputs = sampled_dataset["source"]
    references = sampled_dataset["target"]

    # 3. 存储所有模型的结果
    all_results = {}
    all_predictions = {}

    # 4. 遍历所有模型进行评估
    for model_path, model_name in zip(config.MODEL_PATHS, config.MODEL_NAMES):
        print(f"\n{'#' * 60}")
        print(f"评估模型: {model_name} ({model_path})")
        print(f"{'#' * 60}")

        try:
            # 加载模型和分词器
            tokenizer, model = load_resources(model_path)

            # 生成预测
            preds = generate_batch(model, tokenizer, inputs)

            # 存储预测结果
            all_predictions[model_name] = preds

            # 计算指标
            metrics = compute_metrics_fast(preds, references)
            all_results[model_name] = metrics

            # 打印单个模型报告
            print_evaluation_report(metrics, model_name)

            # 打印样本抽查
            print("\n=== 随机样本抽查 (Check) ===")
            sample_indices = random.sample(range(min(10, len(preds))), min(3, len(preds)))
            for i in sample_indices:
                print(f"原文: {sampled_dataset[i]['source']}")
                print(f"参考: {references[i]}")
                print(f"生成: {preds[i]}")
                print("-" * 30)

            # 释放资源
            del model
            del tokenizer
            if config.DEVICE == "cuda":
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"错误: 初始化或评估模型 {model_path} 时出错: {str(e)}")
            continue

    # 5. 生成综合对比报告
    if all_results:
        generate_comparison_report(all_results)

    # 6. 详细样本对比
    if len(config.MODEL_PATHS) > 1:
        print(f"\n{'=' * 80}")
        print("详细样本对比 (原文 -> 参考译文 -> 各模型预测)")
        print(f"{'=' * 80}")

        # 选择5个有代表性的样本
        contrast_indices = random.sample(range(len(sampled_dataset)), min(5, len(sampled_dataset)))

        for idx in contrast_indices:
            source = sampled_dataset[idx]["source"]
            reference = references[idx]

            print(f"\n样本 #{idx + 1}:")
            print(f"原文:  {source}")
            print(f"参考:  {reference}")
            print("-" * 80)

            for model_name in config.MODEL_NAMES:
                if model_name in all_predictions:
                    pred = all_predictions[model_name][idx]
                    print(f"{model_name}: {pred}")

            print("=" * 80)


if __name__ == "__main__":
    main()