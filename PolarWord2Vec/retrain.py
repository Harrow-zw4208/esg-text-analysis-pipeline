#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Stage 3: ESG Embedding Retraining (retrain.py)

目的：
1. 在 Stage1 ESG finetuned embeddings 基础上
2. 使用 Stage2 emotion_axis 为 seed words 施加投影约束
3. 自定义 loss function，实现 embedding 空间沿 sentiment axis 的微调
4. 可冻结前几轮 seed words 向量，随后解冻继续训练

输入：
- esg_finetuned_w2v.bin  (Stage1 output)
- emotion_axis.npy        (Stage2 output)
- seed_positive.txt       (每行一个正向词)
- seed_negative.txt       (每行一个负向词)
- esg_small_corpus.json   (Stage1小语料)

输出：
- retrained_embeddings.pt (PyTorch tensor 保存)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json

# -----------------------
# 1. 配置参数
# -----------------------
embedding_dim = 200
freeze_seed_epochs = 5
total_epochs = 15
learning_rate = 0.01

# -----------------------
# 2. 加载 Stage1 embeddings
# -----------------------
# 这里假设 esg_finetuned_w2v.bin 已经是 numpy 二维数组或 KeyedVectors 可直接转成 np.array
import cntext as ct
w2v = ct.load_w2v('esg_finetuned_w2v.bin')
vocab = w2v.index_to_key
word2idx = {w: i for i, w in enumerate(vocab)}

# 转成 torch embedding
emb_matrix = torch.tensor([w2v.get_vector(w) for w in vocab], dtype=torch.float32)
emb_matrix = nn.Parameter(emb_matrix)  # 所有向量可微

# -----------------------
# 3. 加载 Stage2 emotion_axis
# -----------------------
emotion_axis = np.load('emotion_axis.npy')
emotion_axis = emotion_axis / np.linalg.norm(emotion_axis)  # 归一化
emotion_axis = torch.tensor(emotion_axis, dtype=torch.float32)

# -----------------------
# 4. 读取 seed words
# -----------------------
def load_seed_words(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip() in word2idx]

positive_words = load_seed_words('seed_positive.txt')
negative_words = load_seed_words('seed_negative.txt')
seed_words = positive_words + negative_words
seed_indices = [word2idx[w] for w in seed_words]

# -----------------------
# 5. 构建投影 loss function
# -----------------------
def axis_projection_loss(emb_matrix, seed_indices, emotion_axis):
    """
    对 seed words 向量做 axis 投影：
    - positive words 投影方向为 +axis
    - negative words 投影方向为 -axis
    """
    device = emb_matrix.device
    loss = torch.tensor(0.0, device=device)
    for idx in seed_indices:
        vec = emb_matrix[idx]
        proj = torch.dot(vec, emotion_axis)
        # 正负符号
        sign = 1.0 if idx in [word2idx[w] for w in positive_words] else -1.0
        # 最小化与 target 方向的差距
        loss += (proj - sign)**2
    loss = loss / len(seed_indices)
    return loss

# -----------------------
# 6. 加载 ESG JSON 语料（仅 context 用于后续扩展）
# -----------------------
esg_json_path = 'esg_small_corpus.json'
with open(esg_json_path, 'r', encoding='utf-8') as f:
    esg_data = json.load(f)
contexts = [item['context'] for item in esg_data]

# -----------------------
# 7. 训练设置
# -----------------------
optimizer = optim.Adam([emb_matrix], lr=learning_rate)

# -----------------------
# 8. 训练循环
# -----------------------
for epoch in range(total_epochs):
    optimizer.zero_grad()
    
    # 冻结前 freeze_seed_epochs 轮 seed word
    if epoch < freeze_seed_epochs:
        emb_matrix.requires_grad_(True)
        grad_mask = torch.ones_like(emb_matrix)
        grad_mask[seed_indices] = 0.0
    else:
        grad_mask = None  # 全部更新
    
    loss = axis_projection_loss(emb_matrix, seed_indices, emotion_axis)
    loss.backward()
    
    # Apply grad mask if freezing
    if grad_mask is not None:
        emb_matrix.grad = emb_matrix.grad * grad_mask
    
    optimizer.step()
    
    print(f"Epoch {epoch+1}/{total_epochs} - Loss: {loss.item():.6f}")

# -----------------------
# 9. 保存微调后的 embedding
# -----------------------
torch.save(emb_matrix.detach(), 'retrained_embeddings.pt')
print("Stage3 retraining 完成，保存为 retrained_embeddings.pt")
