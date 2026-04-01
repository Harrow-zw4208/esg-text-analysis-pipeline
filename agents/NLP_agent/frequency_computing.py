import os
import json
import re
from dotenv import load_dotenv
from collections import defaultdict

# =========================
# Path handling
# =========================

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))

ENV_PATH = os.path.join(ROOT_DIR, ".env")
load_dotenv(ENV_PATH)

JSONL_FOLDER = os.getenv("JSONL_FOLDER", "data/processed_jsonl")
JSONL_FOLDER = os.path.join(ROOT_DIR, JSONL_FOLDER)

if not JSONL_FOLDER:
    raise ValueError("JSONL_FOLDER not found in .env")

JSONL_FOLDER = os.path.join(ROOT_DIR, JSONL_FOLDER)

DICT_DIR = CURRENT_DIR
OUTPUT_DIR = os.path.join(ROOT_DIR, "data", "new_frequency")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "frequency_summary.txt")

# =========================
# Dictionary loader
# =========================

def load_dict(dict_path):
    """
    Returns:
        {
            "keyword": {
                "polarity": int,
                "attribute": str
            }
        }
    """
    d = {}
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                word, polarity, attribute = line.split(",")
                d[word] = {
                    "polarity": int(polarity),
                    "attribute": attribute.lower()
                }
            except ValueError:
                continue
    return d

E_DICT = load_dict(os.path.join(DICT_DIR, "e_dict.txt"))
S_DICT = load_dict(os.path.join(DICT_DIR, "s_dict.txt"))
G_DICT = load_dict(os.path.join(DICT_DIR, "g_dict.txt"))

ALL_ESG_DICT = {**E_DICT, **S_DICT, **G_DICT}

# =========================
# Text processing
# =========================

def tokenize(text):
    """
    Extremely simple tokenizer:
    - Chinese: character-based
    - English: word-based
    """
    text = text.lower()
    tokens = re.findall(r"[\u4e00-\u9fff]|[a-zA-Z]+", text)
    return tokens

# =========================
# Core computation
# =========================

def compute_metrics(text):
    tokens = tokenize(text)
    total_words = len(tokens)

    if total_words == 0:
        return None

    esg_count = 0
    e_count = 0
    s_count = 0
    g_count = 0

    risk_count = 0
    commitment_count = 0
    action_count = 0

    # === 基于 substring 的关键词匹配 ===
    for word, info in ALL_ESG_DICT.items():
        occurrences = text.count(word)
        if occurrences == 0:
            continue

        esg_count += occurrences

        if word in E_DICT:
            e_count += occurrences
        elif word in S_DICT:
            s_count += occurrences
        elif word in G_DICT:
            g_count += occurrences

        if info["polarity"] == -1:
            risk_count += occurrences

        if info["attribute"] == "commitment":
            commitment_count += occurrences
        elif info["attribute"] == "action":
            action_count += occurrences

    metrics = {
        "Total_words": total_words,
        "ESG_intensity": esg_count / total_words,
        "E_intensity": e_count / total_words,
        "S_intensity": s_count / total_words,
        "G_intensity": g_count / total_words,
        "Greenwashing": commitment_count / (action_count + 1),
        "ESG_risk": risk_count / total_words
    }

    return metrics



# =========================
# Main execution
# =========================

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    results = []

    for file in os.listdir(JSONL_FOLDER):
        if not file.endswith(".jsonl"):
            continue

        file_path = os.path.join(JSONL_FOLDER, file)

        aggregated_text = ""

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    aggregated_text += obj.get("text", "") + " "
                except json.JSONDecodeError:
                    continue

        metrics = compute_metrics(aggregated_text)

        if metrics:
            results.append((file, metrics))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for file, m in results:
            out.write(f"File: {file}\n")
            for k, v in m.items():
                out.write(f"{k}: {v:.6f}\n")
            out.write("-" * 40 + "\n")

    print(f"[DONE] Frequency metrics saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
