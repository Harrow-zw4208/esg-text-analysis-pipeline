#Suppose we have positive_words.txt & negative_words.txt

#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Stage 2: 构建情绪轴 (Emotion Axis)

流程：
1. 加载 Stage 1 微调后的 Word2Vec 模型
2. 从 positive_words.txt 读取正向种子词
3. 从 negative_words.txt 读取负向种子词
4. 计算向量中心
5. 构造情绪轴
6. 归一化
7. 保存 axis 向量
"""

import cntext as ct
import numpy as np

# -----------------------
# 1. 加载 Stage 1 微调模型
# -----------------------
model_path = "esg_finetuned_w2v.bin"
print(f"Loading model from {model_path} ...")
w2v = ct.load_w2v(model_path)

# -----------------------
# 2. 读取正向种子词
# -----------------------
with open("positive_words.txt", "r", encoding="utf-8") as f:
    positive_words = [line.strip() for line in f if line.strip()]

# -----------------------
# 3. 读取负向种子词
# -----------------------
with open("negative_words.txt", "r", encoding="utf-8") as f:
    negative_words = [line.strip() for line in f if line.strip()]

print(f"原始正向词数量: {len(positive_words)}")
print(f"原始负向词数量: {len(negative_words)}")

# -----------------------
# 4. 过滤不在词表中的词
# -----------------------
positive_words = [w for w in positive_words if w in w2v.key_to_index]
negative_words = [w for w in negative_words if w in w2v.key_to_index]

print(f"有效正向词数量: {len(positive_words)}")
print(f"有效负向词数量: {len(negative_words)}")

if len(positive_words) == 0 or len(negative_words) == 0:
    raise ValueError("种子词在词表中不存在，请检查词表覆盖情况。")

# -----------------------
# 5. 计算向量中心
# -----------------------
pos_centroid = np.mean([w2v.get_vector(w) for w in positive_words], axis=0)
neg_centroid = np.mean([w2v.get_vector(w) for w in negative_words], axis=0)

# -----------------------
# 6. 构造情绪轴
# -----------------------
emotion_axis = pos_centroid - neg_centroid

# 归一化
emotion_axis = emotion_axis / np.linalg.norm(emotion_axis)

# -----------------------
# 7. 保存情绪轴
# -----------------------
np.save("emotion_axis.npy", emotion_axis)

print("Stage 2 完成：情绪轴已保存为 emotion_axis.npy")
