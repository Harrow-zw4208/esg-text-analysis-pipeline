import os
from dotenv import load_dotenv
from .chunk_transformer import split_folder
from .chunk_filter import filter_folder
from .esg_ranker import generate_esg_report
from .esg_trend_analyzer import generate_esg_trend_report
import argparse
import logging

logger = logging.getLogger(__name__)
if not logger.hasHandlers():
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
    logger.addHandler(ch)
logger.setLevel(logging.INFO)

def run_moonshot_agent(rerun_filter=False):
    """
    Moonshot Agent 全流程（多文件兼容版）：
    1. 批量分块 JSONL
    2. 批量 ESG 筛选（可选跳过）
    3. 循环生成每个文件的 ESG 评估报告

    参数：
    rerun_filter (bool): 是否强制重新执行 ESG 筛选。
                         - True  -> 一定执行 ESG 筛选
                         - False -> 如果已有筛选结果则跳过
    """
    load_dotenv()

    # 路径配置
    jsonl_folder = os.getenv("JSONL_FOLDER", "data/processed_jsonl")
    chunk_folder = os.getenv("CHUNK_FOLDER", "data/chunks")
    filtered_folder = os.getenv("FILTERED_FOLDER", "data/filtered_chunks")
    os.makedirs(chunk_folder, exist_ok=True)
    os.makedirs(filtered_folder, exist_ok=True)

    # Step 1: 批量分块
    logger.info("[INFO] 开始批量分块 JSONL 文件...")
    split_folder(jsonl_folder)
    logger.info("[INFO] JSONL 分块完成。")

    # Step 2: 批量 ESG 筛选
    logger.info("[INFO] 开始批量 ESG 筛选...")
    filter_folder(chunk_folder, filtered_folder)
    logger.info("[INFO] ESG 筛选完成。")

    # Step 3: 循环生成每个文件的 ESG 报告
    filtered_files = sorted([f for f in os.listdir(filtered_folder) if f.endswith(".jsonl")])
    if not filtered_files:
        raise FileNotFoundError(f"{filtered_folder} 中没有找到已筛选的 JSONL 文件")
    
    for idx, filename in enumerate(filtered_files):
        filtered_path = os.path.join(filtered_folder, filename)
        logger.info(f"[INFO] ({idx+1}/{len(filtered_files)}) 生成 ESG 报告：{filename}")
        try:
            report_env, report_soc, report_gov = generate_esg_report(filtered_path)
            # 这里可根据需要将 report_env / report_soc / report_gov 写入文件或数据库
        except Exception as e:
            logger.error(f"[ERROR] 生成 ESG 报告失败：{filename}，原因：{e}")

    logger.info("[INFO] Moonshot Agent 多文件全流程完成：分块 → ESG 筛选 → ESG 评估报告")

    # Step 4: 生成 ESG 趋势分析（多年份整合）
    generate_esg_trend_report()


def main():
    parser = argparse.ArgumentParser(description="运行 Moonshot Agent ESG 分析流程（多文件兼容）")
    parser.add_argument(
        "--overwrite", 
        action="store_true", 
        help="是否强制重新运行 ESG 筛选（默认为 False，即如果已有文件则跳过）"
    )
    args = parser.parse_args()

    run_moonshot_agent(rerun_filter=args.overwrite)

if __name__ == "__main__":
    main()



