#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Part A: ESG 小语料 Word2Vec 微调 (finetune)
流程：
1. 导入中文预训练 Word2Vec 模型 (mda01-24-Word2Vec.200.15.bin)
2. 加载 ESG JSON 小语料 (context + word)
3. 分词 / 处理文本
4. 在 ESG 语料上 finetune
5. 保存微调后的模型
6. 输出示例向量 & context 中心向量
"""

import cntext as ct #pip install
import json
import os

# -----------------------
# 1. 加载预训练模型
# -----------------------
pretrained_path = 'mda01-24-Word2Vec.200.15.bin'  # 请先手动下载到此路径
print(f"Loading pre-trained Word2Vec from {pretrained_path} ...")
w2v_pretrained = ct.load_w2v(pretrained_path)

print("向量维度:", w2v_pretrained.vector_size)
print("词表大小:", len(w2v_pretrained))

# -----------------------
# 2. 加载 ESG JSON 小语料
# -----------------------
esg_json_path = 'esg_context_word.json'  # 你的 ESG JSON 文件路径
with open(esg_json_path, 'r', encoding='utf-8') as f:
    esg_data = json.load(f)

contexts = [item['context'] for item in esg_data]
words = [item['word'] for item in esg_data]  # 供 Part B polar-BERT 使用

print(f"加载 ESG 小语料: {len(contexts)} 条 context")

# -----------------------
# 3. 写入临时文本文件供训练
# -----------------------
corpus_file = 'esg_corpus.txt'
with open(corpus_file, 'w', encoding='utf-8') as f:
    for ctx in contexts:
        f.write(ctx + '\n')

print(f"ESG 语料写入临时文件: {corpus_file}")

# -----------------------
# 4. ESG 文本微调 (finetune)
# -----------------------
print("开始在 ESG 文本上 finetune ...")
w2v_finetuned = ct.Word2Vec(
    corpus_file=corpus_file,
    vector_size=w2v_pretrained.vector_size,
    window_size=15,
    lang='chinese',
    pretrained=w2v_pretrained,
    chunksize=10000,
    min_count=1
)

# -----------------------
# 5. 保存微调后的模型
# -----------------------
finetuned_path = 'esg_finetuned_w2v.bin'
w2v_finetuned.save(finetuned_path)
print(f"微调完成，模型已保存: {finetuned_path}")

# -----------------------
# 6. 测试示例向量 & context 中心向量
# -----------------------
example_word = words[0]  # 示例：取第一条 word
if example_word in w2v_finetuned.key_to_index:
    vec = w2v_finetuned.get_vector(example_word)
    print(f"{example_word} 向量前5维:", vec[:5])

# 计算多个 context 词的中心向量
context_words = words[:3]  # 示例取前3个 word
center_vector = ct.semantic_centroid(wv=w2v_finetuned, words=context_words)
print("context 前3个词的中心向量前5维:", center_vector[:5])

print("Part A 完成，输出可用于 Part B polar-BERT 训练库")
