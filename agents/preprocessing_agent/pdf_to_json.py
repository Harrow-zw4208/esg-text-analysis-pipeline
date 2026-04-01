import pdfplumber #应已从终端中在所在文件夹pip install pdfplumber
import json
import os
import re
from typing import List, Dict, Optional, Tuple

# ========== 识别主标题，从而作为剔除页眉的依据,此处默认首页只有主标题 ==========#
def get_main_header(first_page_text):
    lines = first_page_text.strip().splitlines()
    lines = [line.strip() for line in lines if line.strip()]

    # 标题合并成主标题
    if len(lines) >= 2:
        header = "".join(lines[0:])
    else:
        header = lines[0] if lines else ""

    return header


# ========== 行级噪声识别 ==========
def is_noise_line(line: str) -> bool:
    stripped = line.strip()
    if len(stripped) == 0:
        return True
    if stripped.isdigit() and len(stripped) < 4:
        return True
    # 中文关键词开头的噪声行
    noise_keywords = ["页码", "注", "重要提示", "释义", "致辞", "目录"]
    return any(stripped.startswith(keyword) for keyword in noise_keywords)


# ========== 段落拆分 ==========
def split_paragraphs(text: str):
    # 按两个及以上换行分段
    return [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]


# ========== 段落级噪声剔除 ==========
def is_noise_paragraph(paragraph: str):
    noise_patterns = [
        r"^注[:：]?", r"^释义", r"^重要提示", r"^致辞", r"^目录"
    ]
    return any(re.match(pattern, paragraph) for pattern in noise_patterns)


# ========== 删除结构性内容（如致辞等） ==========
def remove_block_sections(paragraphs):
    clean_paragraphs = []
    skip = False
    block_start_keywords = ["董事长致辞", "监事会致辞", "致辞", "前言"]
    for para in paragraphs:
        if any(keyword in para for keyword in block_start_keywords):
            skip = True
            continue
        if skip and len(para) < 100:
            continue
        if skip and not any(keyword in para for keyword in block_start_keywords):
            if len(para) > 200:  # 假设超过这个长度可恢复为正文
                skip = False
                clean_paragraphs.append(para)
        elif not skip:
            clean_paragraphs.append(para)
    return clean_paragraphs

"""
#该块内容没有较好的设计思路，选择不应用，暂时保留末尾内容
# ========== 截断审计报告/附录/声明类末尾内容 ==========
def truncate_after_tail_section(pages):
    tail_keywords = ["附录"]
    truncated_pages = []
    for page in pages:
        text = page["text"]
        if any(kw in text for kw in tail_keywords):
            print(f"⚠️ 发现尾部内容于第 {page['page_number']} 页，开始截断")
            break
        truncated_pages.append(page)
    return truncated_pages
"""

# ========== 以识别释义页为目的的辅助函数 ==========
def is_glossary_page(text):
    glossary_keywords = ["释义项", "释义内容"]
    return any(kw in text for kw in glossary_keywords)

# ========== 单页清洗 ==========
def clean_page(page_text, main_header=None):
    lines = page_text.splitlines()
    cleaned_lines = []

    for line in lines:
        line = line.strip()
        # 删除匹配主页眉的行
        if main_header and main_header in line:
            continue
        if not is_noise_line(line):
            cleaned_lines.append(line)

    cleaned_text = "\n".join(cleaned_lines)
    paragraphs = split_paragraphs(cleaned_text)
    paragraphs = [p for p in paragraphs if not is_noise_paragraph(p)]
    paragraphs = remove_block_sections(paragraphs)

    return "\n\n".join(paragraphs)

# ========== 主函数 ==========
def convert_pdf_to_json(
    pdf_path: str,
    output_json_path: Optional[str] = None,
    *,
    overwrite: bool = False,
    detect_main_header: bool = True,
    return_data: bool = True
) -> Tuple[List[Dict], Optional[str]]:
    """
    将单个 PDF 提取为页级 JSON（list of {"page_number": int, "text": str}）。

    参数:
      - pdf_path: 输入 PDF 文件路径
      - output_json_path: 如果提供则写入该路径；如果为 None，则不写文件
      - overwrite: 如果 output_json_path 已存在，是否覆盖
      - detect_main_header: 是否尝试从首页自动检测主标题用于去页眉(默认 True)
      - return_data: 是否返回提取的数据（list），默认 True

    返回:
      - (extracted_pages, written_path 或 None)
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"未找到 PDF 文件：{pdf_path}")

    extracted_pages = []
    written_path = None

    try:
        with pdfplumber.open(pdf_path) as pdf:
            main_header = None
            if detect_main_header and pdf.pages:
                first_page_text = pdf.pages[0].extract_text() or ""
                if first_page_text.strip():
                    main_header = get_main_header(first_page_text)

            for i, page in enumerate(pdf.pages):
                raw_text = page.extract_text()
                if not raw_text:
                    # 尝试跳过没有提取文本的页面（例如扫描件）
                    continue

                if is_glossary_page(raw_text):
                    # 小量日志：保留打印或更换为 logging
                    print(f"🧾 [{os.path.basename(pdf_path)}] 第 {i+1} 页为释义页，已跳过")
                    continue

                cleaned = clean_page(raw_text, main_header=main_header)
                if cleaned.strip():
                    extracted_pages.append({
                        "page_number": i + 1,
                        "text": cleaned.strip()
                    })
    except Exception as e:
        # 捕捉单文件异常，调用方可决定如何处理（例如记录或继续）
        raise RuntimeError(f"处理 PDF 时发生错误：{pdf_path} -> {e}")

    # 写文件（可选）
    if output_json_path:
        # 如果已存在且不覆盖，跳过写入
        if os.path.exists(output_json_path) and not overwrite:
            print(f"ℹ️ JSON 已存在且 overwrite=False，跳过写入：{output_json_path}")
            written_path = output_json_path
        else:
            os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
            with open(output_json_path, 'w', encoding='utf-8') as f:
                json.dump(extracted_pages, f, ensure_ascii=False, indent=2)
            written_path = output_json_path
            print(f"✅ 文本初步提取完成并保存为JSON：{output_json_path}")

    return (extracted_pages if return_data else [], written_path)

