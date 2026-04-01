import os
import json
import time
from dotenv import load_dotenv
from typing import List
from .moonshot_client import ask_moonshot  # 先在 moonshot_client.py 实现
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
formatter = logging.Formatter('[%(levelname)s] %(message)s')
ch.setFormatter(formatter)
logger.addHandler(ch)


load_dotenv()
FILTERED_FOLDER = os.getenv("FILTERED_FOLDER", "data/filtered_chunks")
os.makedirs(FILTERED_FOLDER, exist_ok=True)

# 可调的请求间隔（秒），默认 9 秒
SLEEP_SECONDS = float(os.getenv("MOONSHOT_SLEEP_S", "9"))

def _parse_bool_list(text: str) -> List[bool]:
    """
    解析 LLM 返回为布尔列表的文本，容错常见格式：
    - [True, False, true, false, T, F, "T", "F", 1, 0]
    - 允许多余空格、换行
    """
    # 尝试 JSON 解析
    try:
        data = json.loads(text)
        if isinstance(data, list):
            out = []
            for v in data:
                if isinstance(v, bool):
                    out.append(v)
                elif isinstance(v, (int, float)) and v in (0, 1):
                    out.append(bool(v))
                elif isinstance(v, str):
                    sv = v.strip().lower()
                    if sv in ("true", "t", "1", "是", "y"):
                        out.append(True)
                    elif sv in ("false", "f", "0", "否", "n"):
                        out.append(False)
                    else:
                        raise ValueError(f"无法识别的布尔元素: {v}")
                else:
                    raise ValueError(f"无法识别的布尔元素类型: {type(v)}")
            return out
    except Exception:
        pass

    # 退而求其次：粗暴从类似 "[T, F, ...]" 文本里解析
    raw = text.strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    toks = [t.strip().strip('"').strip("'") for t in raw.split(",")]
    out = []
    for t in toks:
        sv = t.lower()
        if sv in ("true", "t", "1", "是", "y"):
            out.append(True)
        elif sv in ("false", "f", "0", "否", "n"):
            out.append(False)
        else:
            # 遇到无法识别的就抛出，交给上层重试/报错
            raise ValueError(f"无法识别的布尔元素: {t}")
    return out

def filter_chunks_esg(jsonl_path, batch_size):
    """
    对分块后的 JSONL 文件进行 ESG 初筛
    jsonl_path: 待筛选 JSONL 文件路径
    batch_size: 每次发送给 LLM 的 chunk 数量
    不返回任何值
    """
    with open(jsonl_path, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    esg_flags = []  # 保存每个 chunk 的 T/F
    batch = [
        "你的定位：你是一个专业的企业ESG分析助手，将会阅读公司年报文本并进行ESG筛选。所有数据均来自公共数据库，确保安全合规。",

        "任务目标：我会分批提供公司年报的标准化文本，请你逐条判断这些文本是否与ESG相关。若相关，则返回 True；若不相关，则返回 False。",

        "分析范围：请仅关注是否存在 ESG 相关内容，不要分析政治口号或政策用语。涉及政策或领导人的内容，请自动忽略。",

        "输入格式：在 role:user 的 content 中，我会提供一个 JSONL 列表，每个元素是一个字典。你只需要判断其中 `chunk_text` 字段是否与 ESG 相关。其他字段（如 section）不用考虑。",

        f"输出要求：请严格返回一个布尔值列表 `[True/False, ...]`，长度必须 **严格等于 {batch_size}**。列表中的每个布尔值顺序对应输入列表中的每条 `chunk_text`。不要输出任何解释、说明、额外元素或换行，只输出布尔列表本身。",

        "判定规则：ESG 相关的内容通常包括以下方面，只有至少存在以下三类内容其中一种的部分内容才可以判定为 True ，否则判定为 False ：\
        \n- 环境（E）：节能减排、碳中和、绿色金融、污染治理、可再生能源、环境保护。\
        \n- 社会（S）：员工权益、劳动安全、消费者权益保护、公益慈善、社会责任、客户隐私保护、乡村振兴。\
        \n- 治理（G）：公司治理结构、股东权利、董事会监督、合规经营、反腐败、风险管理、信息披露透明度。\
        \n以下内容不属于 ESG 范畴，若存在大量下类内容，ESG内容极少或完全没有，应判定为 False ：\
        \n- 一般业务战略、市场拓展、产品设计、客户分层。\
        \n- 与政治口号、政策宣传、党政建设、领导人讲话相关的表述。\
        \n- 纯粹的经营模式、风险管理考量、技术平台升级、数字化口号或文化口号。",

        "防误判追加说明：凡是银行业务战略、市场拓展、金融产品（如绿色金融、普惠金融、科技金融）、客户服务模式，不论是否带有 ESG 相关字眼，都不应当判定为 ESG 内容，除非文本语意明确涉及企业自身的环境责任、社会责任或公司治理实践。\
        \n- 尤其不能把常规合规性披露和财务合规当成 ESG。",

        "典型负面案例1：例如以下文本——‘董事会保证年度报告真实、准确、完整，审计机构出具无保留意见，报告提示了信用风险、市场风险、流动性风险、操作风险、法律风险，并披露利润分配方案’。这一类内容属于财务合规和一般性经营风险管理，**不属于 ESG 信息**。遇到类似情况，请一律判定为 False。", 

        "典型负面案例2：例如以下文本——‘持续推进零售和对公业务升级，优化客户分层管理，强化产品组合与服务体验，提升数字化营销与运营效率；加强内部风险控制与合规管理，完善审批流程与数据治理，推动组织协同和员工专业能力建设；深化投资交易能力与市场研究，优化资产配置与交易策略，以实现稳健收益和长期业务增长’。这一类内容属于公司运营、管理与风险控制，不属于 ESG 信息。遇到类似情况，请一律判定为 False。", 
        
    ]

    base_instructions_len = len(batch)
    batch_index = 0

    for i, chunk in enumerate(chunks):
        """
        if 131 <= i <= 150:   # 跳过第 131-140 个 chunk
            print("skipping certain chunks as commanded...")
            continue
        """
        batch.append(chunk)
        # 每 batch_size 个或者最后一个 batch
        if (len(batch) - base_instructions_len) == batch_size or i == len(chunks) - 1:
            # 调用 Moonshot，假设返回长度 = len(batch) 的布尔列表
            batch.append(f"这是第{batch_index}个批次，请你做出独立回答，确保返回布尔列表。")
            chunks_str = "\n".join(
                [json.dumps({"content": c["chunk_text"]}, ensure_ascii=False) 
                 for c in batch[base_instructions_len:] if isinstance(c, dict)]
            )
            messages = [
                {"role": "system", "content": "\n".join(batch[0:base_instructions_len]) + f"\n批次说明：这是第{batch_index}个批次，请你做出独立回答，确保返回长度正确的布尔列表。"},
                {"role": "user", "content": chunks_str}
            ]
            resp_text = ask_moonshot(messages)

            # 解析为布尔列表
            bool_list = _parse_bool_list(resp_text)
            expected_len = batch_size
            assert len(bool_list) == expected_len, f"返回布尔列表长度不匹配: 期望 {expected_len}，实际 {len(bool_list)}"
            esg_flags.extend(bool_list)

            print(f"one batch of chunks successfully processed, batch index {batch_index}, each batch consists of {batch_size} chunks, now proceeding...")
            print(f"processed_response: {bool_list}")
            batch_index += 1
            
            # 速率限制：每次请求后睡眠
            time.sleep(SLEEP_SECONDS)

            # 重置 batch
            batch = batch[:base_instructions_len]

    # 生成新的 JSONL 文件，只保留 ESG 相关 chunk
    filtered_chunks = [c for c, flag in zip(chunks, esg_flags) if flag]
    base_name = os.path.splitext(os.path.basename(jsonl_path))[0]
    output_path = os.path.join(FILTERED_FOLDER, f"filtered_{base_name}.jsonl")
    with open(output_path, "w", encoding="utf-8") as f_out:
        for chunk in filtered_chunks:
            f_out.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"[INFO] ESG 初筛完成，输出文件: {output_path}（共 {len(filtered_chunks)}/{len(chunks)} 条为 ESG 相关）")

""" 追加多文件模式兼容性 """
def filter_folder(input_folder, output_folder):
    files = sorted(os.listdir(input_folder))

    if len(files) > 1:
        logger.info(f"[多文件模式] 检测到 {len(files)} 个文件，开始批处理…")

    for idx, filename in enumerate(files):
        logger.info(f"开始处理文件 {idx+1}/{len(files)}：{filename}")

        input_path = os.path.join(input_folder, filename)
        try:
            filter_chunks_esg(input_path, batch_size=10)
        except Exception as e:
            logger.error(f"处理 {filename} 失败：{e}")

