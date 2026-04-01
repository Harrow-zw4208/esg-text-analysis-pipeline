import os
import json
import time
from dotenv import load_dotenv
from typing import List
from .moonshot_client import ask_moonshot  # 使用 moonshot_client 提供的接口

#日志维护工具
import logging

logger = logging.getLogger(__name__)
if not logger.hasHandlers():  # 避免重复添加 handler
    ch = logging.StreamHandler()  # 输出到终端
    ch.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
    logger.addHandler(ch)

logger.setLevel(logging.INFO)  # 设置最低输出级别


load_dotenv()
ESG_REPORT_FOLDER = os.getenv("ESG_REPORT", "data/esg_report")
os.makedirs(ESG_REPORT_FOLDER, exist_ok=True)

#retry包装
def safe_ask(messages, retries=3, sleep=2):
    for attempt in range(retries):
        try:
            return ask_moonshot(messages)
        except Exception as e:
            logger.warning(f"请求失败，第 {attempt+1} 次重试：{e}")
            time.sleep(sleep)
    raise RuntimeError("Moonshot 请求连续失败，终止。")


# 可调的请求间隔（秒），默认 9 秒
SLEEP_SECONDS = float(os.getenv("MOONSHOT_SLEEP_S", "9"))

def generate_esg_report(filtered_jsonl_path: str, batch_size: int = 40):
    """
    根据 ESG 初筛后的 JSONL 文件，生成公司 ESG 发展情况的整体报告
    filtered_jsonl_path: 已经由 chunk_filter.py 生成的 ESG 筛选后 JSONL 文件
    batch_size: 每次发送给 LLM 的 chunk 数量
    """
    with open(filtered_jsonl_path, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    if not chunks:
        logger.warning(f"输入文件 {filtered_jsonl_path} 为空，无法生成 ESG 报告。")
        return

    # 存储三个维度的结果（分批）
    report_env, report_soc, report_gov = [], [], []

    # 三套指令模板
    base_header = [
        "你的定位：你是一名专业的企业 ESG 研究员。",
        "任务目标：我会分批提供 ESG 相关文本，请你仅基于这些文本撰写报告部分。",
        "输出要求：\n"
        "- 输出必须为连续的自然语言，不要包含 JSON、布尔值或额外解释。\n"
        "- 内容简明扼要，只提取最核心的信息，不要展开背景说明，不要堆叠过多数据。\n"
        "- 如果没有相关信息，请直接写“暂无”。\n"
        "- 不要提出建议或总结，只需陈述和概述 ESG 相关内容。\n"
        "- 内容精炼，保留核心要点，段落不超过 3 段。若无信息写“暂无。"
    ]

    env_instructions = "\n".join(base_header + ["请仅生成 环境(Environment) 部分内容。"])
    soc_instructions = "\n".join(base_header + ["请仅生成 社会(Social) 部分内容。"])
    gov_instructions = "\n".join(base_header + ["请仅生成 治理(Governance) 部分内容。"])

    batch_index = 0
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i:i + batch_size]
        chunks_str = "\n".join(
            [json.dumps({"content": c["chunk_text"]}, ensure_ascii=False) for c in batch_chunks]
        )

        # E
        messages_env = [
            {"role": "system", "content": env_instructions + f"\n这是第{batch_index}批 ESG 文本。"},
            {"role": "user", "content": chunks_str}
        ]
        resp_env = safe_ask(messages_env).strip()
        report_env.append(resp_env)
        time.sleep(SLEEP_SECONDS)

        # S
        messages_soc = [
            {"role": "system", "content": soc_instructions + f"\n这是第{batch_index}批 ESG 文本。"},
            {"role": "user", "content": chunks_str}
        ]
        resp_soc = safe_ask(messages_soc).strip()
        report_soc.append(resp_soc)
        time.sleep(SLEEP_SECONDS)

        # G
        messages_gov = [
            {"role": "system", "content": gov_instructions + f"\n这是第{batch_index}批 ESG 文本。"},
            {"role": "user", "content": chunks_str}
        ]
        resp_gov = safe_ask(messages_gov).strip()
        report_gov.append(resp_gov)
        time.sleep(SLEEP_SECONDS)

        logger.info(f"已处理第 {batch_index} 批 ESG 文本，共 {len(batch_chunks)} 条。")
        batch_index += 1

        return report_env, report_soc, report_gov

def compress_reports(sections: List[str], label: str) -> str:
    """
    压缩函数：每次取若干段落进行凝练，直到只剩 1 条
    """
    round_index = 0
    while len(sections) > 1:
        previous_len = len(sections)  # <- 保存当前轮长度
        new_sections = []
        for i in range(0, len(sections), 3):  # 每次取3个进行压缩
            group = sections[i:i + 3]
            group_text = "\n\n".join(group)
            compress_prompt = [
                {"role": "system", "content":
                    f"你是一名专业的 ESG 研究员。请对以下{label}部分的多段文本进行压缩，保留核心信息，不新增内容，压缩后最多 1 段，不超过 1000 字。"
                    "保留核心信息，不要新增信息，不要提出建议，不要展开背景。"
                    "输出必须是自然语言段落。"},
                {"role": "user", "content": group_text}
            ]
            resp = safe_ask(compress_prompt).strip()
            new_sections.append(resp)
            time.sleep(SLEEP_SECONDS)
        sections = new_sections
        round_index += 1
        logger.info(
            f"[COMPRESS-{label}] Round {round_index}: size {previous_len} -> {len(sections)}"
        )
    return sections[0]


