import os

import torch
import re
from transformers import BartForConditionalGeneration, BertTokenizer

import torch
import re
from transformers import BartForConditionalGeneration, BertTokenizer


class ClassicalTranslator:
    def __init__(self, model_path, device=None, max_seq_length=128):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len = max_seq_length
        #print(f"Loading model from {model_path} to {self.device}...")

        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        self.model = BartForConditionalGeneration.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        if self.device == "cuda":
            self.model.half()

    def _get_token_count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=True))

    import re

    def _smart_split(self, text):
        # 0. 清洗：去除空白符
        text = re.sub(r'\s+', '', text)
        if not text:
            return []

        # ============================
        # 1. 第一层：基于大标点断句 (。！？)
        # ============================
        raw_segments = re.split(r'([。！？；!?;])', text)

        sentences = []
        current_sent = ""

        for i, seg in enumerate(raw_segments):
            current_sent += seg
            if seg in "。！？；!?;":
                # 检查下一个片段是否是右引号，防止将引号切断
                if i + 1 < len(raw_segments) and raw_segments[i + 1] in ["”", "’", "'", '"']:
                    continue
                else:
                    sentences.append(current_sent)
                    current_sent = ""

        if current_sent:
            sentences.append(current_sent)
        # ============================
        # 1.2. 过滤：清洗无效句子
        # 逻辑：检查句子是否包含至少一个有效字符（汉字、字母或数字）
        # ============================
        valid_sentences = []
        for sent in sentences:
            # 这里的正则 r'[\u4e00-\u9fa5a-zA-Z0-9]' 用于匹配：
            # \u4e00-\u9fa5 : 常用汉字
            # a-zA-Z       : 英文大小写
            # 0-9          : 数字
            # 如果包含了以上任意一个字符，就认为是有意义的句子
            if sent and re.search(r'[\u4e00-\u9fa5a-zA-Z0-9]', sent):
                valid_sentences.append(sent)

        sentences = valid_sentences

        # ============================
        # 1.5. 新增：基于逗号的细粒度切分
        # 逻辑：如果单句过长(超过 Soft Limit)，尝试按逗号进一步拆解
        # ============================

        # 这里需要先定义限制，确保判定标准一致
        HARD_LIMIT = self.max_len - 47
        SOFT_LIMIT = 78  # 您可以在此调整触发逗号切分的阈值

        fine_grained_sentences = []

        for sent in sentences:
            sent_len = self._get_token_count(sent)

            # 只有当句子长度超过软限制，才进行逗号拆分
            if sent_len > SOFT_LIMIT:
                # 按逗号切分，同时保留逗号
                sub_segments = re.split(r'([,，])', sent)
                buffer = ""
                for sub in sub_segments:
                    buffer += sub
                    # 如果遇到逗号，或者buffer已经很长了，就作为一个分段存入
                    if sub in ",，":
                        fine_grained_sentences.append(buffer)
                        buffer = ""
                if buffer:
                    fine_grained_sentences.append(buffer)
            else:
                # 如果没超过限制，保持原样
                fine_grained_sentences.append(sent)

        #print(fine_grained_sentences)
        return fine_grained_sentences

    def _force_split_long_text(self, text, limit):
        """处理极长无标点句子的兜底逻辑"""
        chunks = []
        while text:
            split_idx = min(len(text), limit - 5)
            # 回退以确保token不溢出
            while self._get_token_count(text[:split_idx]) > limit and split_idx > 0:
                split_idx -= 1
            if split_idx == 0: split_idx = 1
            chunks.append(text[:split_idx])
            text = text[split_idx:]
        return chunks

    def generate(self, text, beam_size=5):
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_len,
            truncation=True,
            padding=True
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=self.max_len,
                num_beams=beam_size,
                no_repeat_ngram_size=7,
                length_penalty=1.2,
            )
        return self.tokenizer.decode(generated_ids[0], skip_special_tokens=True).replace(" ", "")

    def translate(self, text):
        chunks = self._smart_split(text)
        results = []
        # print(f"Debug: Split into {len(chunks)} chunks.") # 调试用
        for chunk in chunks:
            results.append(self.generate(chunk))
        return "".join(results)

def scan_models(MODEL_SEARCH_DIRS):
    """
    遍历 MODEL_SEARCH_DIRS，自动构建模型配置字典。
    仅收录包含 'config.json' 的文件夹，确保是有效模型。
    """
    dynamic_config = {}

    for root_dir in MODEL_SEARCH_DIRS:
        # 处理相对路径转绝对路径，防错
        abs_root = os.path.abspath(root_dir)

        if not os.path.exists(abs_root):
            print(f"[Warning] 模型目录不存在，已跳过: {abs_root}")
            continue

        # 获取该目录下所有子项目
        try:
            subitems = os.listdir(abs_root)
        except OSError:
            continue

        # 过滤出是文件夹且包含 config.json 的项
        valid_models = []
        for item in subitems:
            full_path = os.path.join(abs_root, item)
            config_path = os.path.join(full_path, "config.json")

            if os.path.isdir(full_path) and os.path.exists(config_path):
                valid_models.append(item)
        valid_models.sort(key=natural_sort_key)
        # 构建配置字典
        for model_dir_name in valid_models:
            # key: 用文件夹名作为唯一ID (例如 "checkpoint-7051")
            # value: 包含显示名称和绝对路径
            dynamic_config[model_dir_name] = {
                "path": os.path.join(abs_root, model_dir_name),
                "name": f"{model_dir_name}",  # 前端显示的名称

            }

    return dynamic_config

def natural_sort_key(s):
    """
    辅助函数：用于实现自然排序（让 checkpoint-10000 排在 checkpoint-2000 后面）
    """
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split('([0-9]+)', s)]

if __name__ == "__main__":

    MODEL_PATHS = [
         "D:/360MoveData/Users/Q/Desktop/Qimo5/oldtext/test",# 你的主要模型目录
    #"D:/360MoveData/Users/Q/Desktop/Qimo5/oldtext/bart_classical_final_optimized",
     #"D:/360MoveData/Users/Q/Desktop/Qimo5/oldtext/bart_classical_chinese_finetuned",  # 你的主要模型目录
    # "D:/360MoveData/Users/Q/Desktop/Qimo5/oldtext/aaaa",  # 你的主要模型目录
    # "D:/360MoveData/Users/Q/Desktop/Qimo5/oldtext/huhuh",  # 你的主要模型目录
     #"D:/360MoveData/Users/Q/Desktop/Qimo5/oldtext/wc"
    ]

    pathandnames= scan_models(MODEL_PATHS)
    texts = [
        #"傍晚时分，天空慢慢暗下来，西边还留着一点淡红的光。远处的山变得灰蒙蒙的，像蒙了一层薄纱。河边的树静静地站着，叶子上沾着些细碎的水珠，风轻轻吹过，水珠慢慢滚下来，落在水面上，溅起小小的涟漪。水面平平的，映着天空的颜色，偶尔有小鱼游过，留下一道浅浅的痕迹。岸边的草还是绿的，夹杂着几朵小小的白花，在风里轻轻晃着。空气里有淡淡的湿意，闻起来很清爽，让人心里安安静静的。"
        #"清晨天刚亮，东边的天空透着淡淡的亮。林间飘着一层白蒙蒙的雾气，像轻轻盖着的薄布。阳光慢慢穿过来，在叶子上投下细碎的光点。地上落着不少枯黄的叶子，踩上去沙沙响。旁边的小溪流着清冽的水，水底的小石子看得清清楚楚，水流过石头，发出哗哗的声音。几只小鸟在树枝上跳来跳去，叽叽地叫着。风一吹，树枝轻轻晃，雾气慢慢散开，空气里带着草木的味道，清新又舒服，让人忍不住放慢脚步，只想静静地看着这一切。"
        #"午后的太阳不那么晒人，暖暖地照在田埂上。路边的芦苇长得高高的，绿油油的秆子顶着白白的穗子，被风一吹，整丛都轻轻晃起来，像在招手。不远处的池塘里，水清清的，能看到水底圆圆的鹅卵石，几只蜻蜓飞过来，翅膀一点水面，溅起一圈圈小小的波纹，然后又飞走了。岸边的草丛里，青蛙蹲在叶子上，“呱呱”地叫着，声音脆生生的。田埂尽头的村子里，冒出几缕淡淡的炊烟，慢悠悠地飘向天空。风里带着青草和泥土的味道，还有一点淡淡的花香，吹在脸上凉凉的，让人觉得心里软软的，不想往前走，只想坐在田埂上，看着这一片安安静静的景色。"
        "秋日的午后，阳光斜斜地照在院子里，暖暖地裹着墙角的老藤。老藤的枝条弯弯绕绕，缠着矮矮的围墙，叶子有的黄了，有的还带着点绿，被风一吹，慢慢悠悠飘下来，落在院中的石桌上。石桌上积着薄薄一层枯叶，旁边的茶花树开着几朵粉嫩嫩的花，半开半合的，花瓣上沾着点细碎的灰尘，几只小蜜蜂在花蕊旁嗡嗡地转着圈。院角的竹子长得直直的，影子投在地上，被阳光拉得长长的，风一吹，竹影就轻轻晃来晃去，像在地上画着淡淡的线。空气里带着点桂花的甜香，混着泥土的湿气，吸一口清清爽爽的。偶尔有几声麻雀的叽叽声，从院外的树枝上传来，过后又恢复了安安静静的，让人只想坐在石凳上，眯着眼晒太阳，听着叶子飘落的声音。"
        # 维度一：【极简史笔】vs【流水账】
        # 测试点：看模型是否敢于大量删减动词，使用名物化结构。
        # ==========================================
        # 鉴别点：
        # - 史笔型（高极简）："雨雪，军大饥，死者过半。"（极度压缩，去主语）
        # - 平庸型：        "天降大雪，军队很饥饿，死的人超过一半。"（保留了“很”、“的”）
        # "天上突然下起了大雪，军队里非常饥饿，死去的人超过了一半。",

        # # 鉴别点：
        # # - 史笔型："帝怒，斩之。"（极其有力）
        # # - 啰嗦型："皇帝很生气，就把他杀了。"
        # "皇帝非常生气，立刻下令把他给杀了。",
        #
        # # ==========================================
        # # 维度二：【意象渲染（诗性）】vs【直白陈述】
        # # 测试点：看模型遇到景物时，是堆砌颜色（红绿），还是调用专用词汇（朱/翠/苍）。
        # # ==========================================
        # # 鉴别点：
        # # - 诗词型（雅致）："残阳铺水，瑟瑟如血。" / "落霞孤鹜"
        # # - 直白型（无味）："夕阳照在水上，看起来像红色的血。"
        # "夕阳照在水面上，波光粼粼的，颜色看起来像鲜血一样红。",
        #
        # # 鉴别点：
        # # - 诗词型："空山新雨" / "万籁俱寂"
        # # - 直白型："山里刚下雨，没有人说话。"
        # "山里刚刚下过雨，空气很清新，周围一个人也没有，非常安静。",
        #
        # # ==========================================
        # # 维度三：【骈文对仗（韵律）】vs【散文逻辑】
        # # 测试点：输入两个并列句，看模型是否强行凑成“四六”句式。
        # # ==========================================
        # # 鉴别点：
        # # - 骈文型（强迫症）："云飞天际，鸟鸣林间。"（字数严格对应）
        # # - 散文型（自然）："云在天上飘，鸟在树林里叫。"
        # "白色的云在天上飘动，黄色的鸟在树林里叫唤。",
        #
        # # 鉴别点：
        # # - 骈文型："悲欢离合，古今同慨。"
        # # - 散文型："人的悲伤和快乐，从古到今都是一样的。"
        # "不管是悲伤还是快乐，或者是离别还是团聚，古人和今人都是一样的。",
        #
        # # ==========================================
        # # 维度四：【典雅敬语（礼貌）】vs【市井口语】
        # # 测试点：测试模型对人称代词和敬语的敏感度。
        # # ==========================================
        # # 鉴别点：
        # # - 典雅型："敢问足下欲何往？" / "敬以此酒进公。"
        # # - 口语型："问你去哪？" / "请你喝这杯酒。"
        # "我想请问您一下，您打算要去哪里呢？请让我敬您一杯酒吧。",
        #
        # # 鉴别点：
        # # - 典雅型（甚至有点酸）："窃以为不可。" / "愚意以为..."
        # # - 直爽型："吾以为不可。" / "我不这么看。"
        # "依我个人的浅薄见解来看，这件事恐怕是不行的。",
        #
        # # ==========================================
        # # 维度五：【哲学概念（道/儒）】vs【生硬翻译】
        # # 测试点：输入抽象道理，看模型是否会“掉书袋”。
        # # ==========================================
        # # 鉴别点：
        # # - 哲理型（深度）："死生亦大矣。" / "人生如寄。"
        # # - 浅显型："活着和死去都是大事。"
        # "活着和死去，这真的是非常重大的事情啊，人生就像暂时寄居在天地之间。",
        #
        # # 鉴别点：
        # # - 哲理型："过犹不及。" / "满招损。"
        # # - 直译型："做得太多和做得不够是一样的。"
        # "事情做得过头了，其实和做得不够是一样的，没有什么区别。",
        #
        # # ==========================================
        # # 维度六：【高难度：情感爆发】
        # # 测试点：激烈情绪的表达。
        # # ==========================================
        # # 鉴别点：
        # # - 豪放型（苏轼/辛弃疾风）："老夫聊发少年狂！"
        # # - 婉约型（李清照风）："怎一个愁字了得。"
        # # - 呆板型："我很想发狂。"
        # "我虽然老了，但今天特别高兴，简直想发疯一样大喊大叫。",
        #
        # # 鉴别点：
        # # - 悲情型（楚辞风）："魂兮归来！" / "断肠人在天涯。"
        # # - 普通型："我很想回家。"
        # "我的灵魂好像都丢了，心里难受得像断了一样，只想回到故乡去。"
    ]
    print(texts)
    for i,model in pathandnames.items():
        path,name=model.items()
        translator = ClassicalTranslator(path[1], max_seq_length=128)
        results = []
        for text in texts:
            result = translator.translate(text)
            results.append(result)
        print(f"\n[{name[1]}翻译]:\n{results}")




