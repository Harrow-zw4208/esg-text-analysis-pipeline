#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Stage 4: ESG Polarity Scoring Interface
功能：
- 加载 retrained embeddings 和 emotion axis
- 输入中文段落
- 输出 polarity 分数（映射到 [0,2] 或 [-1,1]）
"""

import torch
import numpy as np
import jieba  # 中文分词

# -----------------------
# 1. 加载训练好的 embedding 和 emotion axis
# -----------------------
EMBEDDINGS_PATH = 'retrained_embeddings.pt'
EMOTION_AXIS_PATH = 'emotion_axis.npy'
VOCAB_PATH = 'vocab.npy'  # 假设保存了 word -> idx 映射

embeddings_data = torch.load(EMBEDDINGS_PATH)
if isinstance(embeddings_data, dict):
    embeddings = embeddings_data['embeddings']
    word2idx = embeddings_data['word2idx']
else:
    embeddings = embeddings_data
    # 需要另行提供 word2idx
    word2idx = np.load(VOCAB_PATH, allow_pickle=True).item()

embedding_dim = embeddings.shape[1]
emotion_axis = np.load(EMOTION_AXIS_PATH)
emotion_axis = emotion_axis / np.linalg.norm(emotion_axis)

# -----------------------
# 2. Polarity 计算函数
# -----------------------
def compute_polarity(text: str, mapping='0_2'):
    """
    输入:
        text: 中文段落
        mapping: '0_2' -> [0,2], 'minus1_1' -> [-1,1]
    输出:
        polarity_score: float
    """
    # 中文分词
    words = list(jieba.cut(text))
    vecs = []

    for w in words:
        idx = word2idx.get(w, None)
        if idx is not None:
            vec = embeddings[idx].numpy()
            vecs.append(vec)
    if len(vecs) == 0:
        # 没有匹配到任何词，返回中性值
        if mapping == '0_2':
            return 1.0
        else:
            return 0.0

    # 计算段落向量：简单平均
    paragraph_vec = np.mean(vecs, axis=0)

    # 投影到情感轴
    score = float(np.dot(paragraph_vec, emotion_axis))

    # 映射
    if mapping == '0_2':
        # 假设原始score范围 [-max_abs, max_abs]
        # 我们先取绝对最大值作为归一化因子
        max_abs = 5.0  # 可调节，根据实际训练结果
        score = (score / (2*max_abs)) + 1  # 映射到[0,2]
        score = max(0.0, min(2.0, score))
    elif mapping == 'minus1_1':
        max_abs = 5.0
        score = score / max_abs
        score = max(-1.0, min(1.0, score))
    else:
        raise ValueError("mapping must be '0_2' or 'minus1_1'")

    return score

# -----------------------
# 3. 外部调用示例
# -----------------------
if __name__ == '__main__':
    test_text = "公司积极推进绿色能源项目，但面临监管风险。"
    polarity = compute_polarity(test_text, mapping='0_2')
    print(f"段落 polarity: {polarity:.3f}")
