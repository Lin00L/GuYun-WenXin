import json
import random
import re
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Set
from tqdm import tqdm

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AncientTextPreprocessor:
    def __init__(self, root_dir: str, output_dir: str, split_ratio: float = 1.0,
                 train_only_whitelist: List[str] = None, max_seq_len: int = 128):
        """
        初始化预处理器
        :param max_seq_len: 单条文本最大长度（字符数），超过此长度将被丢弃
        """
        self.root_dir = Path(root_dir)
        self.output_dir = Path(output_dir)
        self.split_ratio = split_ratio
        self.max_seq_len = max_seq_len  # 【新增】长度限制参数

        # 正常数据容器
        self.data_pairs: List[Dict[str, str]] = []
        # 脏数据容器 (用于记录和审查)
        self.discarded_pairs: List[Dict[str, str]] = []

        # 白名单设置
        self.train_only_whitelist = set(train_only_whitelist) if train_only_whitelist else set()

        # 预编译正则
        self.re_src_prefix = re.compile(r'^\s*古文[:：]\s*')
        self.re_tgt_prefix = re.compile(r'^\s*现代文[:：]\s*')

        # 内容检测正则：匹配任意单词字符（包括汉字、字母、数字、下划线）
        self.re_has_content = re.compile(r'\w')

        # 校勘记与脏数据特征词
        self.collation_keywords = [
            "应作“", "当作“", "疑作“", "一作“", "误作“",  # 改字
              "案：", "按：",  # 注释引用
            "■", "□" ,"字通", # OCR 乱码
        ]
        pattern_str = "|".join(map(re.escape, self.collation_keywords))
        self.re_contamination = re.compile(pattern_str)

        # 描述性文本开头（非翻译）
        self.re_description = re.compile(r'^(主要阐述|本篇|简介|选自|节选自)')

        # 确保输出目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _read_file_robust(self, file_path: Path) -> Optional[List[str]]:
        """鲁棒的文件读取"""
        encodings = ['utf-8', 'gb18030']
        for enc in encodings:
            try:
                content = file_path.read_text(encoding=enc)
                return content.splitlines()
            except UnicodeDecodeError:
                continue
            except Exception as e:
                logger.error(f"无法读取文件 {file_path}: {e}")
                return None
        logger.warning(f"跳过文件 (编码无法识别): {file_path}")
        return None

    def _extract_book_name(self, file_path: Path) -> str:
        try:
            rel_path = file_path.relative_to(self.root_dir)
            return rel_path.parts[0]
        except Exception:
            return "Unknown"

    def _is_contaminated(self, src: str, tgt: str) -> Tuple[bool, str]:
        """
        检测数据是否污染
        Return: (是否污染, 原因描述)
        """
        # 1. 【新增逻辑】长度检测
        # 注意：这里计算的是字符长度(len)，不是Token数量。通常字符数 > Token数
        if len(src) > self.max_seq_len:
            return True, f"Source超长 ({len(src)} > {self.max_seq_len})"
        if len(tgt) > self.max_seq_len:
            return True, f"Target超长 ({len(tgt)} > {self.max_seq_len})"

        # 2. 检查是否只包含标点符号
        if not self.re_has_content.search(src):
            return True, "Source 只包含标点符号"
        if not self.re_has_content.search(tgt):
            return True, "Target 只包含标点符号"

        # 3. 检查完全相同 (Copy-paste error)
        if src == tgt:
            return True, "Source与Target内容完全相同"

        # 4. 检查校勘记关键词
        if self.re_contamination.search(src):
            return True, f"Source包含校勘关键词: {self.re_contamination.search(src).group()}"
        if self.re_contamination.search(tgt):
            return True, f"Target包含校勘关键词: {self.re_contamination.search(tgt).group()}"

        # 5. 检查描述性文本
        if self.re_description.search(src) or self.re_description.search(tgt):
            return True, "包含描述性/简介文本"

        return False, ""

    def _add_pair(self, src: str, tgt: str, book: str):
        """
        统一添加数据的入口
        """
        clean_src = src.strip()
        clean_tgt = tgt.strip()

        if not clean_src or not clean_tgt:
            return

        # 执行污染检测
        is_dirty, reason = self._is_contaminated(clean_src, clean_tgt)

        data_entry = {
            "source": clean_tgt,  # 现代文
            "target": clean_src,  # 古文
            "source_book": book
        }

        if is_dirty:
            data_entry["reject_reason"] = reason
            self.discarded_pairs.append(data_entry)
        else:
            self.data_pairs.append(data_entry)

    def _process_scenario_a(self, dir_path: Path, source_book: str) -> int:
        src_lines = self._read_file_robust(dir_path / "source.txt")
        tgt_lines = self._read_file_robust(dir_path / "target.txt")

        if src_lines is None or tgt_lines is None: return 0
        if len(src_lines) != len(tgt_lines):
            logger.warning(f"行数不匹配 {dir_path}")
            return 0

        start_count = len(self.data_pairs)
        for src, tgt in zip(src_lines, tgt_lines):
            self._add_pair(src, tgt, source_book)
        return len(self.data_pairs) - start_count

    def _process_scenario_b(self, dir_path: Path, source_book: str) -> int:
        lines = self._read_file_robust(dir_path / "bitext.txt")
        if lines is None: return 0

        start_count = len(self.data_pairs)
        current_src = None

        for line in lines:
            line = line.strip()
            if not line: continue

            if self.re_src_prefix.match(line):
                current_src = self.re_src_prefix.sub('', line).strip()
            elif self.re_tgt_prefix.match(line) and current_src:
                current_tgt = self.re_tgt_prefix.sub('', line).strip()
                if current_src and current_tgt:
                    self._add_pair(current_src, current_tgt, source_book)
                    current_src = None

        return len(self.data_pairs) - start_count

    def scan_and_extract(self):
        logger.info("正在扫描目录结构...")
        all_dirs = [p for p in self.root_dir.rglob("*") if p.is_dir()]
        logger.info(f"发现 {len(all_dirs)} 个子目录，开始处理...")

        for dir_path in tqdm(all_dirs, desc="Processing"):
            source_book = self._extract_book_name(dir_path)
            if (dir_path / "source.txt").exists() and (dir_path / "target.txt").exists():
                self._process_scenario_a(dir_path, source_book)
            elif (dir_path / "bitext.txt").exists():
                self._process_scenario_b(dir_path, source_book)

    def save_datasets(self):
        total = len(self.data_pairs)
        discarded_count = len(self.discarded_pairs)

        if total == 0:
            logger.error("未提取到有效数据！")
            return

        logger.info(f"提取统计: 有效数据 {total} 条, 剔除脏数据 {discarded_count} 条")

        if discarded_count > 0:
            dirty_log_path = self.output_dir / "dirty_data.jsonl"
            logger.info(f"正在写入异常数据日志: {dirty_log_path}")
            self._write_jsonl(dirty_log_path, self.discarded_pairs)

        train_only_data = []
        splittable_data = []

        for item in self.data_pairs:
            book_name = item.get("source_book", "")
            if book_name in self.train_only_whitelist:
                train_only_data.append(item)
            else:
                splittable_data.append(item)

        random.shuffle(splittable_data)
        split_idx = int(len(splittable_data) * self.split_ratio)

        train_from_split = splittable_data[:split_idx]
        val_data = splittable_data[split_idx:]

        final_train_data = train_only_data + train_from_split
        random.shuffle(final_train_data)

        self._write_jsonl(self.output_dir / "train.jsonl", final_train_data)
        self._write_jsonl(self.output_dir / "val.jsonl", val_data)

        logger.info(f"处理完成！")
        logger.info(f"训练集: {len(final_train_data)} 条")
        logger.info(f"验证集: {len(val_data)} 条")

    def _write_jsonl(self, path: Path, data: List[Dict]):
        with open(path, 'w', encoding='utf-8') as f:
            for entry in data:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')


if __name__ == "__main__":
    # ================= 配置区域 =================
    INPUT_ROOT = "./data"
    OUTPUT_DIR = "./jsondata"
    MAX_SEQ_LEN = 111  # 可在此修改长度阈值

    # 白名单：只进训练集
    TRAIN_ONLY_WHITELIST = ["诗词","千字文","三字经","弟子规","朱子家训","公孙龙子"]
    # ===========================================

    processor = AncientTextPreprocessor(
        root_dir=INPUT_ROOT,
        output_dir=OUTPUT_DIR,
        train_only_whitelist=TRAIN_ONLY_WHITELIST,
        max_seq_len=MAX_SEQ_LEN
    )
    processor.scan_and_extract()
    processor.save_datasets()