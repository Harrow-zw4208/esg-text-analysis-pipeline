# utils/ner_utils.py

import re
from transformers import pipeline

# 使用 HuggingFace 上真实存在的 RoBERTa-Base CLUENER2020 NER 模型
ner_pipeline = pipeline(
    "ner",
    model="uer/roberta-base-finetuned-cluener2020-chinese",
    aggregation_strategy="simple"
)

# NER 返回中识别人名的标签（以 PER 或 Name 类别为准）
PERSON_TAGS = {"PER", "NAME", "PERSON"}

def _extract_person_entities(result) -> set[str]:
    """
    从 HuggingFace pipeline 输出中提取人名字符串集合。
    例如 result:
    [
      { 'entity_group': 'PER', 'word': '谢永林', 'start': 0, 'end': 3, 'score': ... },
      ...
    ]
    """
    persons = set()
    for ent in result:
        label = ent.get("entity_group") or ent.get("entity") or ""
        if label.upper() in PERSON_TAGS:
            word = ent.get("word") or ""
            if word:
                persons.add(word)
    return persons

def replace_person_names(text: str, placeholder: str = "[PERSON]") -> str:
    """
    检测并将文本中的中文专有人名替换为占位符。
    使用“最长优先”避免子串误替换；
    使用中文字符边界确保精确替换。
    """
    if not text or not text.strip():
        return text

    result = ner_pipeline(text)
    persons = _extract_person_entities(result)
    if not persons:
        return text

    # 按名字长度降序排列，避免较短名字先被替换掉部分
    names = sorted(persons, key=len, reverse=True)
    cjk_class = r"\u3400-\u4dbf\u4e00-\u9fff\u00B7·"

    new_text = text
    for name in names:
        if not name:
            continue
        pattern = rf"(?<![{cjk_class}]){re.escape(name)}(?![{cjk_class}])"
        new_text = re.sub(pattern, placeholder, new_text)

    return new_text


