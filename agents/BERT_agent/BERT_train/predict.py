import torch
from transformers import BertTokenizer, BertForSequenceClassification
import config

label_map = {0:"positive", 1:"negative", 2:"neutral"}

tokenizer = BertTokenizer.from_pretrained(config.MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(config.MODEL_PATH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

def predict_polarity(text, target_word):
    if target_word not in text:
        return None
    enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=config.MAX_LEN)
    with torch.no_grad():
        logits = model(**{k:v.to(device) for k,v in enc.items()}).logits
    pred = logits.argmax(dim=1).item()
    return label_map[pred]

