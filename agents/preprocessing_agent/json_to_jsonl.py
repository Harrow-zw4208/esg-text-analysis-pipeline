import json
import re
import os
import sys # for importing from utils (utils is not a package, it doesn't have __init__)
from dotenv import load_dotenv


load_dotenv()
utils_path = os.getenv("UTILS_PATH")
if utils_path:
    abs_utils_path = os.path.abspath(utils_path)
    if abs_utils_path not in sys.path:
        sys.path.append(abs_utils_path)


# 从 utils 导入 NER 人名替换函数
from ner_utils import replace_person_names

# ========== 敏感/政治词汇替换函数 ==========
import re

def replace_political_words(text: str) -> str:
    """
    替换文本中的敏感/政治词汇（支持换行和空格变体）。
    参数:
        text: str，需要处理的段落文本
    返回:
        str，已替换敏感词的文本
    """

    # 定义敏感词及替换词，后续可以扩展
    replacement_dict = {
        # 人物相关
        r"习近平": "[敏感人物1]",
        r"习近\s*平": "[敏感人物1]",   # 支持换行或空格
        r"习近": "[敏感人物1]", 
        r"李克强": "[敏感人物2]",
        r"邓小平": "[敏感人物3]",

        # 思想、口号
        r"社会主义": "[敏感思想1]",
        r"一国两制": "[敏感思想2]",
        r"亲属官场": "[敏感思想3]",
        r"红色基因": "[敏感思想4]",
        r"红色": "[敏感思想5]",
        r"从严治党": "[敏感口号1]",
        r"全面从严": "[敏感口号2]",
        r"四个全面": "[敏感口号3]",

        # 组织相关
        r"党中央": "[敏感组织1]",
        r"共产党": "[敏感组织2]",
        r"中共中央": "[敏感组织3]",
        r"国务院": "[敏感组织4]",
        r"中央军委": "[敏感组织5]",
        r"人民解放军": "[敏感组织6]",
        r"纪委": "[敏感组织7]",
        r"全国人大": "[敏感组织8]",
        r"党": "[敏感组织]",

        # 会议、计划
        r"二十大": "[敏感会议1]",
        r"二十届二中、三中全会、中央\s*金融工作会议": "[敏感会议1]",
        r"二十届二中、三中全会、中央": "[敏感会议1]",
        r"中央经济工作会议": "[敏感会议2]",
        r"十四五": "[敏感计划1]",

        # 职位信息
        r"任职": "[敏感个人信息1]",
        r"兼职": "[敏感个人信息2]",
        r"监事": "[敏感职位信息1]",
        r"董事": "[敏感职位信息2]",
        r"行长": "[敏感职位信息3]",
        r"财务官": "[敏感职位信息4]",
        r"院长": "[敏感职位信息5]",
        r"教授": "[敏感职位信息6]",
        r"导师": "[敏感职位信息7]",
        r"会长": "[敏感职位信息8]",
        r"主任": "[敏感职位信息9]",
        r"理事": "[敏感职位信息10]",

        # 公司信息
        r"股权": "[敏感公司信息1]",
        r"持股": "[敏感公司信息2]",
        r"报酬": "[敏感公司信息3]",
        r"薪酬": "[敏感公司信息4]",
        r"控股": "[敏感公司信息5]",

        # 其他词汇
        r"党性": "[敏感词汇1]",
        r"党建工作": "[敏感词汇2]",
        r"税": "[敏感词汇]",
        r"处罚": "[敏感行为]",
        r"洗钱": "[行为]",
        r"恐怖": "[性质]",
        r"刑事": "[事件]",
        r"仲裁": "[行为]",

        # 示例名字
        r"冀光恒": "[name]",
    }

    # 遍历字典，用 re.sub 进行替换（忽略换行和空格差异）
    for key, val in replacement_dict.items():
        text = re.sub(key, val, text, flags=re.MULTILINE)

    return text






#文字主标题格式+数字副标题格式识别样例
#check point 1
main_heading_pattern = r'^第[一二三四五六七八九十]+[章节]'
#check point 2
sub_heading_pattern = r'^(\d+\.\d+(?:\.\d+)*)([\s、.]+)(.+)'
chinese_sub_heading_pattern = r'^([一二三四五六七八九十百千]+)、(.+)'
# 两种subheading格式都可能，经过先行页的判定决定整个文章采用哪种pattern识别subheading


# ========== 文本清洗工具函数 ==========
def parse_section_num(section_num_str):
    """将数字副标题转化为列表格式便于比较"""
    return list(map(int, section_num_str.strip().split('.')))

def is_section_num_adjacent(prev, curr, recent_num_sec): #输入格式为string；recent_num_sec维护最近一次真实数字标题，防止prev为非数字标题豁免错误数字的情况；stored初始值可以豁免
    """检测数字副标题是否正常延伸/增长，排除数据表中的小数数据混淆/跨页引用混淆"""
    if (bool(re.fullmatch(r'(\d+\.)*\d+', prev)) is False) or (bool(re.fullmatch(r'(\d+\.)*\d+', curr)) is False):
        if recent_num_sec == "initial value":
            return True
        #循环调用，对比对象变成所存储的recent_num_sec
        return is_section_num_adjacent(recent_num_sec, curr, recent_num_sec)
    prev_parts = parse_section_num(prev)
    curr_parts = parse_section_num(curr)

    min_len = min(len(prev_parts), len(curr_parts))
    divergence_index = None

    # 找到第一个不相等的位置，其对应index由divergence_index存储；如果新值是小者直接false
    for i in range(min_len):
        if curr_parts[i] != prev_parts[i]:
            if curr_parts[i] < prev_parts[i]:
                return False
            else:
                divergence_index = i
                break

    if divergence_index is None:
        # 前置位相同
        if len(prev_parts) >= len(curr_parts): # 新值必须比旧值长度大且后面所有值均为1
            return False
        else:
            return all(x == 1 for x in curr_parts[min_len:])
    # 可以进入到这一步的，新值一定是大的那一位       
    # 1. 当前值必须只比前值大1
    if curr_parts[divergence_index] != prev_parts[divergence_index] + 1:
        return False
    # 2. 后续的所有 curr 元素必须是1（或无）
    for i in range(divergence_index + 1, len(curr_parts)):
        if curr_parts[i] != 1:
            return False

    return True
    

def split_into_paragraphs(text):
    """按换行拆分为段落"""
    return [p.strip() for p in text.split('\n') if p.strip()]

def is_sub_heading(paragraph):
    """判断是否为编号标题（要求包含至少一个点）"""
    return re.match(sub_heading_pattern, paragraph.strip()) is not None # 只识别paragraph开头是否符合x.x/x.x.x格式，由于编号标题前必定换行，该判断标准合理

# 对并行概念定义对称格式的函数
def is_chinese_sub_heading(paragraph):
    """判断是否为汉字编号标题（格式：一、 / 十一、 / 一百、）"""
    return re.match(chinese_sub_heading_pattern, paragraph.strip()) is not None

def is_main_heading(paragraph):
    """判断是否为文字主标题"""
    return re.match(main_heading_pattern, paragraph.strip()) is not None # 主标题识别

def extract_sub_heading(paragraph):
    """提取编号和标题，只保留标题中的前半个短语"""
    #理论上只在is_sub_heading成功时被上层函数调用，无需再次判断是否为heading paragraph
    match = re.match(sub_heading_pattern, paragraph.strip())
    if match is not None:
        section_num = match.group(1)
        raw_title = match.group(3).strip()
        # 截取遇到空格或标点的第一个短语作为标题
        title = re.split(r'[ ：:\n，,。]', raw_title)[0]
        return section_num, title # 将内容为heading的paragraph分割成编号标题+文字标题的格式输出，默认存在文字标题，没有纯数字标题的情况；默认所有标题都会附带数字标注

# 同样的，对并行subheading定义对称函数
def extract_chinese_sub_heading(paragraph):
    """提取汉字编号和标题，只保留标题中的前半个短语"""
    match = re.match(chinese_sub_heading_pattern, paragraph.strip())
    if match is not None:
        section_num = match.group(1)   # 一 / 十一 / 一百
        raw_title = match.group(2).strip()

        # 与你原逻辑保持一致：截取第一个短语
        title = re.split(r'[ ：:\n，,。]', raw_title)[0]

        return section_num, title

def extract_main_heading(paragraph):
    """直接返回原文即可"""
    return paragraph
    

def group_by_sections(
    flag,
    paragraphs,
    page_number,
    stored,
    previous_section=None,
    previous_title=None,
    previous_chapter=None,
    subheading_pattern="number"
):
    """将段落按编号标题结构化，并保留页码"""

    # === 根据 subheading_pattern 选择使用的 subheading 识别函数 ===
    if subheading_pattern == "number":
        _is_sub_heading = is_sub_heading
        _extract_sub_heading = extract_sub_heading
    elif subheading_pattern == "chinese":
        _is_sub_heading = is_chinese_sub_heading
        _extract_sub_heading = extract_chinese_sub_heading
    else:
        raise ValueError("subheading_pattern 必须为 'number' 或 'chinese'")

    sections = []
    current_section = {"chapter":"非正文", "section": "非正文", "title": "非正文", "content": [], "page": page_number} 

    # 若提供了上一页的 section/title，则将其作为当前段落的默认归属，用于页间信息衔接
    if previous_section is not None or previous_title is not None or (previous_chapter is not None and previous_chapter != "非正文"):
        current_section["section"] = previous_section
        current_section["title"] = previous_title
        current_section["chapter"] = previous_chapter

    for p in paragraphs: # 对于每个原先以换行为分割的字符串
        if _is_sub_heading(p): # 若字符串是sub-heading paragraph内容
            if flag:
                continue # flag为真时跳过不更新内容
            sec_num, sec_title = _extract_sub_heading(p)
            if current_section["content"] and is_section_num_adjacent(current_section["section"], sec_num, stored):
                sections.append(current_section)
                current_section = {
                    "chapter" : previous_chapter, 
                    "section": sec_num or "识别失败",
                    "title": sec_title,
                    "content": [],
                    "page": page_number
                }
            elif not is_section_num_adjacent(current_section["section"], sec_num, stored):
                current_section["content"].append(p)
            else:
                current_section = {
                    "chapter" : previous_chapter, 
                    "section": sec_num or "识别失败",
                    "title": sec_title,
                    "content": [],
                    "page": page_number
                }   
        elif is_main_heading(p):
            if flag == True:
                flag = False
                if current_section["content"]:
                    sections.append(current_section)
                previous_chapter = extract_main_heading(p)
                if bool(re.fullmatch(r'(\d+\.)*\d+', current_section["section"])) is True:
                    stored = current_section["section"]
                current_section = {
                    "chapter" : previous_chapter,
                    "section": "此处为章节总览/本章节无附属小节", 
                    "title": "此处为章节总览/本章节无附属小节", 
                    "content": [],
                    "page": page_number
                }
            else:
                if previous_chapter != extract_main_heading(p): # 第一次识别到页眉的情况（先于真正主标题）
                    flag = True
                else: # 在识别过主标题之后识别到页眉的情况
                    continue
        else:
            if flag:
                continue
            current_section["content"].append(p)

    if current_section["content"]:
        sections.append(current_section)

    return flag, sections, current_section["section"], stored, current_section["title"], previous_chapter

# ========== 主函数 ==========

def convert_json_to_jsonl(input_json_path, output_jsonl_path):
    with open(input_json_path, 'r', encoding='utf-8') as f:
        pages = json.load(f)

    # ========= 新增：subheading_pattern 自动判定逻辑 =========
    number_count = 0
    chinese_count = 0

    for page in pages[:15]:
        text = page["text"]
        paragraphs = split_into_paragraphs(text)
        for p in paragraphs:
            if is_sub_heading(p):
                number_count += 1
            if is_chinese_sub_heading(p):
                chinese_count += 1

    if number_count > chinese_count:
        subheading_pattern = "number"
    else:
        subheading_pattern = "chinese"
    # ========================================================

    structured_sections = []
    # 进入page循环之前设置初始值
    previous_section = None
    previous_title = None
    previous_chapter = "非正文"
    flag = False # flag用于调控页眉错误识别为主标题的问题
    stored = "initial value" # stored于is_section_num_adjacent调用

    for page in pages:
        text = page["text"] #normalize_text(page["text"])废用
        paragraphs = split_into_paragraphs(text)
        flag, sections, previous_section, stored, previous_title, previous_chapter = group_by_sections(
            flag,
            paragraphs,
            page["page_number"],
            stored,
            previous_section,
            previous_title,
            previous_chapter,
            subheading_pattern=subheading_pattern
        )
        structured_sections.extend(sections)

    os.makedirs(os.path.dirname(output_jsonl_path), exist_ok=True)
    with open(output_jsonl_path, 'w', encoding='utf-8') as out:
        for section in structured_sections:
            processed_content = [
                replace_person_names(replace_political_words(p))
                for p in section["content"]
            ]
            out.write(json.dumps({
                "chapter": section["chapter"], 
                "section": section["section"],
                "title": section["title"],
                "page": section["page"],
                "text": "\n".join(processed_content)
            }, ensure_ascii=False) + "\n")

    print(f"✅ 清洗完成并保存为 JSONL：{output_jsonl_path}")



