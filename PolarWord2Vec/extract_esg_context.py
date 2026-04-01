#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
extract_esg_context.py

功能:
- 遍历 "年报收集" 文件夹下的所有 txt 文件
- 根据关键词.txt 提取 ESG 相关上下文
- 输出 JSON 文件: context-word 格式
"""

import os
import json
import re

# -----------------------
# 参数配置
# -----------------------
report_folder = '年报收集'     # 存放年报 TXT 的文件夹
keywords_file = '关键词.txt'   # 存放 ESG 关键词，每行一个中文词
output_file = 'esg_context_word.json'  # 输出 JSON 文件

# 上下文提取长度（关键词前后各取 n 个字符）
context_radius = 50  # 可调整

# -----------------------
# 读取关键词
# -----------------------
with open(keywords_file, 'r', encoding='utf-8') as f:
    keywords = [line.strip() for line in f if line.strip()]

print(f"读取 {len(keywords)} 个 ESG 关键词")

# -----------------------
# 遍历 TXT 文件并提取 context-word
# -----------------------
results = []

for filename in os.listdir(report_folder):
    if not filename.endswith('.txt'):
        continue
    file_path = os.path.join(report_folder, filename)
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    print(f"处理文件: {filename}, 长度 {len(text)} 字符")

    # 对每个关键词进行搜索
    for kw in keywords:
        # 找到所有出现位置
        for match in re.finditer(re.escape(kw), text):
            start = max(match.start() - context_radius, 0)
            end = min(match.end() + context_radius, len(text))
            context = text[start:end].replace('\n', ' ')
            results.append({
                'context': context,
                'word': kw,
                'source_file': filename
            })

# -----------------------
# 输出 JSON 文件
# -----------------------
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"提取完成，生成 JSON 文件: {output_file}, 共 {len(results)} 条记录")
