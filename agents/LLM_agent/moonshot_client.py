import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("MOONSHOT_API_KEY")
BASE_URL = "https://api.moonshot.ai/v1"  # Moonshot API 基础地址

# 初始化客户端
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

def ask_moonshot(messages, model="moonshot-v1-128k", temperature=0.0, max_tokens=200): # 8192 max_tokens调控输出长度
    """
    调用 Moonshot LLM 完成对 messages 的处理。
    
    messages: list of dicts, 每个 dict 需有 role 和 content
    返回：str，模型返回文本
    """
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        # Moonshot 返回的文本通常在 choices[0].message.content
        return response.choices[0].message.content.strip() if response.choices else None
    
    except Exception as e:
        print(f"[ERROR] Moonshot API 请求失败: {e}")
        return None
