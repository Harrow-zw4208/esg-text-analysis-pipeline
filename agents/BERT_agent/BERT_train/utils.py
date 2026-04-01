import re

def clean_text(text):
    return re.sub(r'\s+', '', text)

def label_to_id(label):
    return {"positive":0,"negative":1,"neutral":2}[label]

def id_to_label(idx):
    return {0:"positive",1:"negative",2:"neutral"}[idx]
