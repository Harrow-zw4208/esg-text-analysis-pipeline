# error_finder.py
import os
import json
import time
import traceback
from dotenv import load_dotenv

MAX_CHARS_PER_PIECE = 3000   # 一级切分：防止段落过长
SUB_CHUNK_SIZE = 200           # 二级切分：按 指定长度 个字符再细分
SLEEP_SECONDS = 0.3

# === 全局调用时间控制 ===
LAST_CALL_TIME = 0
MIN_CALL_INTERVAL = 10   # 单位：秒

# === 自动定位项目根目录：回退两级 ===
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))

# === 加载根目录下的 .env ===
ENV_PATH = os.path.join(ROOT_DIR, ".env")
load_dotenv(ENV_PATH)

WARNING_CONTENT = os.getenv("WARNING_CONTENT", "data/warning_content")

# === 从 moonshot_client 导入 ask_moonshot ===
try:
    from moonshot_client import ask_moonshot
except Exception:
    def ask_moonshot(messages):
        raise RuntimeError("请正确导入 moonshot_client.py 中的 ask_moonshot 函数")


def split_into_pieces(text: str, max_chars: int = MAX_CHARS_PER_PIECE):
    """
    一级切分：将大段文本按段落+长度限制分割成合适的块。
    """
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    pieces, buf = [], []

    def flush():
        if buf:
            pieces.append("\n\n".join(buf))
            buf.clear()

    for para in [p for p in text.split("\n\n") if p.strip()]:
        if sum(len(x) for x in buf) + len(buf) * 2 + len(para) <= max_chars:
            buf.append(para)
        else:
            flush()
            if len(para) <= max_chars:
                buf.append(para)
            else:
                for i in range(0, len(para), max_chars):
                    pieces.append(para[i:i+max_chars])
    flush()

    if not pieces:
        for i in range(0, len(text), max_chars):
            pieces.append(text[i:i+max_chars])

    return pieces


def split_into_subchunks(text: str, size: int = SUB_CHUNK_SIZE):
    """
    二级切分：把 piece 再拆分成更小的子块，例如每 8 个字符。
    """
    return [text[i:i+size] for i in range(0, len(text), size)]


def call_moonshot_safely(text: str):
    global LAST_CALL_TIME
    now = time.time()
    elapsed = now - LAST_CALL_TIME
    if elapsed < MIN_CALL_INTERVAL:
        time.sleep(MIN_CALL_INTERVAL - elapsed)

    try:
        messages = [{"role": "user", "content": text}]
        resp = ask_moonshot(messages)
        LAST_CALL_TIME = time.time()  # 更新最后调用时间
        return True, resp, None
    except Exception as e:
        return False, str(e), traceback.format_exc()



def process_jsonl_file(jsonl_path: str):
    dirname = os.path.dirname(jsonl_path)
    base = os.path.splitext(os.path.basename(jsonl_path))[0]
    error_out = os.path.join(dirname, f"{base}_errors.txt")

    print(f"[INFO] Processing: {jsonl_path}")
    error_lines = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                msg = f"[Line {line_num}] JSON parse error: {e}\nRaw: {line}\n"
                print(msg)  # 即时输出
                error_lines.append(msg)
                continue

            text = obj.get("content") or obj.get("chunk_text") or ""
            if not text:
                msg = f"[Line {line_num}] Empty content.\nRaw: {line}\n"
                print(msg)  # 即时输出
                error_lines.append(msg)
                continue


            # 一级切分（大段 -> piece）
            pieces = split_into_pieces(text)
            for pi, piece in enumerate(pieces, start=1):
                # 二级切分（piece -> subchunk）
                subchunks = split_into_subchunks(piece, SUB_CHUNK_SIZE)
                ###
                print(subchunks)
                for si, sub in enumerate(subchunks, start=1):
                    print(f"[START] Line {line_num} Piece {pi}/{len(pieces)} Sub {si}/{len(subchunks)}")

                    ok, result, tb = call_moonshot_safely(sub)

                    if ok:
                        print(f"[SUCCESS] Line {line_num} Piece {pi}/{len(pieces)} Sub {si}/{len(subchunks)}")
                    else:
                        msg = (
                            f"----- ERROR BEGIN -----\n"
                            f"[Line {line_num} | Piece {pi}/{len(pieces)} | Sub {si}/{len(subchunks)}]\n"
                            f"Triggered Text:\n{sub}\n\n"
                            f"Error Message: {result}\n"
                            f"Traceback:\n{tb}"
                            "\n----- ERROR END -----\n"
                        )
                        print(msg)
                        error_lines.append(msg)

                    time.sleep(SLEEP_SECONDS)

    if error_lines:
        with open(error_out, "w", encoding="utf-8") as out:
            out.write("\n".join(error_lines))
        print(f"[INFO] Errors saved to: {error_out}")
    else:
        print("[INFO] No errors triggered.")


def main():
    target_path = os.path.join(ROOT_DIR, WARNING_CONTENT)
    print(f"[DEBUG] ROOT_DIR = {ROOT_DIR}")
    print(f"[DEBUG] WARNING_CONTENT = {WARNING_CONTENT}")
    print(f"[DEBUG] Resolved path = {target_path}")

    if not os.path.exists(target_path):
        raise FileNotFoundError(f"Path not found: {target_path}")

    if os.path.isdir(target_path):
        files = sorted(
            os.path.join(target_path, fn)
            for fn in os.listdir(target_path)
            if fn.lower().endswith(".jsonl")
        )
        if not files:
            raise FileNotFoundError(f"No .jsonl under {target_path}")
        for fp in files:
            process_jsonl_file(fp)
    else:
        process_jsonl_file(target_path)


if __name__ == "__main__":
    main()


