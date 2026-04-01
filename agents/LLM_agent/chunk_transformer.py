import json
import os
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
formatter = logging.Formatter('[%(levelname)s] %(message)s')
ch.setFormatter(formatter)
logger.addHandler(ch)


# 读取 .env 配置
load_dotenv()
CHUNK_FOLDER = os.getenv("CHUNK_FOLDER")

def split_jsonl_with_metadata(jsonl_path, chunk_size=1000, chunk_overlap=0):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    structured_chunks = []
    
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            text = entry["text"]
            
            # 按 chunk 切分
            chunks = splitter.split_text(text)
            
            for i, chunk in enumerate(chunks):
                structured_chunks.append({
                    **{k: v for k, v in entry.items() if k != "text"},  # 保留原有元数据
                    "chunk_id": i,
                    "chunk_text": chunk
                })
    
    os.makedirs(CHUNK_FOLDER, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(jsonl_path))[0]
    output_path = os.path.join(CHUNK_FOLDER, f"chunked_{base_name}.jsonl")

    # 覆盖写入 w 模式，存储到output_path（在本函数内写死）
    with open(output_path, "w", encoding="utf-8") as out_f:
        for chunk in structured_chunks:
            out_f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    
    print(f"[INFO] 分块完成，输出文件已保存到: {output_path}")
    return structured_chunks

""" 包装批量处理逻辑并维护日志 """
def split_folder(input_folder, chunk_size=1000, chunk_overlap=0):
    files = sorted([f for f in os.listdir(input_folder) if f.endswith(".jsonl")])

    if len(files) > 1:
        print(f"[INFO] 检测到 {len(files)} 个 JSONL 文件，将进入多文件分块模式")

    for idx, filename in enumerate(files):
        jsonl_path = os.path.join(input_folder, filename)
        print(f"[INFO] ({idx+1}/{len(files)}) 开始分块文件：{filename}")

        try:
            split_jsonl_with_metadata(jsonl_path, chunk_size, chunk_overlap)
        except Exception as e:
            print(f"[ERROR] 处理文件 {filename} 时出错：{e}")


