import json
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification
import config  # 导入参数

# --- 1. 读取训练数据 ---
with open(config.TRAIN_DATA, "r", encoding="utf-8") as f:
    data = json.load(f)

texts = [item["text"] for item in data]
labels_map = {"positive":0, "negative":1, "neutral":2}
labels = [labels_map[item["label"]] for item in data]

# --- 2. Dataset ---
class ESGDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=config.MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
dataset = ESGDataset(texts, labels, tokenizer)
loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)

# --- 3. 模型 ---
model = BertForSequenceClassification.from_pretrained("bert-base-chinese", num_labels=3)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# --- 4. 优化器 ---
optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE)

# --- 5. 训练循环 ---
for epoch in range(config.EPOCHS):
    model.train()
    for batch in loader:
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} finished")

# --- 6. 保存 ---
model.save_pretrained(config.MODEL_PATH)
tokenizer.save_pretrained(config.MODEL_PATH)
