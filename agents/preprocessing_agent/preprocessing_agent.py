import os
from dotenv import load_dotenv
from .pdf_to_json import convert_pdf_to_json
from .json_to_jsonl import convert_json_to_jsonl
#import的两个函数针对单个文件进行转化，agent将负责遍历循环工作

class PreprocessingAgent:
    def __init__(self):
        # 加载项目根目录的 .env 配置
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        dotenv_path = os.path.join(base_dir, '.env')
        load_dotenv(dotenv_path)

        # 读取路径变量
        self.pdf_folder = os.path.join(base_dir, os.getenv("PDF_FOLDER"))
        self.json_folder = os.path.join(base_dir, os.getenv("JSON_FOLDER"))
        self.jsonl_folder = os.path.join(base_dir, os.getenv("JSONL_FOLDER"))

    def run(self, overwrite=False):
        print("\n👉文件清洗&格式化开始...")
        print(f"开始批量处理 PDF 文件，路径：{self.pdf_folder}")
        # 确保json输出目录存在
        os.makedirs(self.json_folder, exist_ok=True)
        # 调用 pdf_to_json 批量转换
        for filename in os.listdir(self.pdf_folder):
            if filename.lower().endswith('.pdf'):
                pdf_path = os.path.join(self.pdf_folder, filename)
                # 构造对应的json输出路径，改后缀为.json
                json_filename = os.path.splitext(filename)[0] + '.json'
                json_path = os.path.join(self.json_folder, json_filename)
                if not os.path.exists(json_path) or overwrite:
                    convert_pdf_to_json(pdf_path, json_path)
                else:
                    print(f"⚠检测到正在转换已处理的同名文件，跳过pdf->json流程，文件为：{json_filename}")
                    continue

        print(f"开始批量转换 JSON 文件，路径：{self.json_folder}")
        # 调用 json_to_jsonl 批量转换
        os.makedirs(self.jsonl_folder, exist_ok=True)
        for filename in os.listdir(self.json_folder):
            if filename.lower().endswith('.json'):
                json_path = os.path.join(self.json_folder, filename)
                # 构造对应的jsonl输出路径，改后缀为.jsonl
                jsonl_filename = os.path.splitext(filename)[0] + '.jsonl'
                jsonl_path = os.path.join(self.jsonl_folder, jsonl_filename)
                if not os.path.exists(jsonl_path) or overwrite:  # 注意这里判断jsonl_path是否存在
                    convert_json_to_jsonl(json_path, jsonl_path)
                else:
                    print(f"⚠检测到正在转换已处理的同名文件，跳过json->jsonl流程，文件为：{jsonl_filename}")
                    continue
        print("👏文件清洗&格式化已完成\n")



