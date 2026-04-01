import os
import time
from dotenv import load_dotenv
from typing import List
from .moonshot_client import ask_moonshot

import logging

logger = logging.getLogger(__name__)
if not logger.hasHandlers():
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
    logger.addHandler(ch)
logger.setLevel(logging.INFO)

load_dotenv()

ESG_REPORT_FOLDER = os.getenv("ESG_REPORT", "data/esg_report")
OUTPUT_PATH = os.getenv("ESG_TREND_REPORT", "data/esg_trend_report.txt")
SLEEP_SECONDS = float(os.getenv("MOONSHOT_SLEEP_S", "9"))


def safe_ask(messages, retries=3, sleep=2):
    for attempt in range(retries):
        try:
            return ask_moonshot(messages)
        except Exception as e:
            logger.warning(f"请求失败，第 {attempt+1} 次重试：{e}")
            time.sleep(sleep)
    raise RuntimeError("Moonshot 请求连续失败，终止。")


def read_esg_reports() -> List[str]:
    files = [
        f for f in os.listdir(ESG_REPORT_FOLDER)
        if f.endswith(".txt")
    ]
    if not files:
        raise FileNotFoundError("未找到任何 ESG 报告 txt 文件")

    files.sort()  # 依赖你现在文件名中含年份
    reports = []

    for f in files:
        path = os.path.join(ESG_REPORT_FOLDER, f)
        with open(path, "r", encoding="utf-8") as file:
            reports.append(f"[{f}]\n{file.read()}")

    logger.info(f"已读取 {len(reports)} 份年度 ESG 报告")
    return reports


def summarize_dimension(reports: List[str], label: str) -> str:
    """
    对同一维度（E / S / G）进行跨年度趋势总结
    """
    system_prompt = (
        "你的身份：你是一名专业的 ESG 分析师。\n"
        f"任务：以下是同一家公司在不同年份的 {label} 报告内容。\n"
        "请你仅基于这些文本，对该维度随时间的发展变化进行专业评估和总结。\n"
        "要求：\n"
        "- 只基于提供文本，不引入外部信息\n"
        "- 重点分析趋势、持续性、成熟度变化\n"
        "- 不要逐年复述，不要罗列年份\n"
        "- 使用连续自然语言，不超过 3 段\n"
        "- 不要提出建议\n"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(reports)}
    ]

    resp = safe_ask(messages).strip()
    time.sleep(SLEEP_SECONDS)
    return resp


def generate_esg_trend_report():
    reports = read_esg_reports()

    logger.info("开始生成 ESG 趋势分析报告...")

    env_summary = summarize_dimension(reports, "环境(Environment)")
    soc_summary = summarize_dimension(reports, "社会(Social)")
    gov_summary = summarize_dimension(reports, "治理(Governance)")

    final_report = (
        f"环境(Environment)：\n{env_summary}\n\n"
        f"社会(Social)：\n{soc_summary}\n\n"
        f"治理(Governance)：\n{gov_summary}"
    )

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(final_report)

    logger.info(f"ESG 趋势分析报告已生成：{OUTPUT_PATH}")
