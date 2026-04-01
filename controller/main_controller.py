#how to start: cd main_controller文件夹实际所在位置
#how to start: python3 -m controller.main_controller

import os
import shutil

def clear_data_folder(base_dir):
    """
    清空 base_dir 下除了 'annual_reports_pdf' 以外的所有文件夹内容，
    保留文件夹本身。
    """
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path) and item != "annual_reports_pdf":
            # 遍历文件夹内部内容并删除
            for sub_item in os.listdir(item_path):
                sub_path = os.path.join(item_path, sub_item)
                if os.path.isfile(sub_path) or os.path.islink(sub_path):
                    os.remove(sub_path)
                    print(f"已删除文件: {sub_path}")
                elif os.path.isdir(sub_path):
                    shutil.rmtree(sub_path)
                    print(f"已删除子文件夹: {sub_path}")

            
def clear_pycaches(base_dir):
    for root, dirs, files in os.walk(base_dir):
        for dir_name in dirs:
            if dir_name == "__pycache__":
                cache_path = os.path.join(root, dir_name)
                shutil.rmtree(cache_path)
                print(f"已删除: {cache_path}")

from agents.preprocessing_agent import PreprocessingAgent
from agents.LLM_agent import moonshot_agent
from agents.NLP_agent import nlp_agent

def ask_for_overwrite_setting(prompt="写入时是否覆盖已有文件？(y/n/t/f): "):
    """返回 True/False"""
    valid_inputs = {"y": True, "Y": True, "t": True, "T": True,
                    "n": False, "N": False, "f": False, "F": False}
    while True:
        user_input = input(prompt).strip()
        if user_input in valid_inputs:
            return valid_inputs[user_input]
        else:
            print("❌ 输入无效，请输入 y/n/t/f (不区分大小写)。")


def ask_for_skip(prompt="是否跳过此流程？(y/n): "):
    """返回 True 表示跳过"""
    valid_inputs = {"y": True, "Y": True, "n": False, "N": False}
    while True:
        user_input = input(prompt).strip()
        if user_input in valid_inputs:
            return valid_inputs[user_input]
        else:
            print("❌ 输入无效，请输入 y/n")
    

def main():

    # ---------------------------
    # 0. 清空 /data 文件夹
    # ---------------------------
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data")
    if ask_for_skip("是否跳过清空 /data 下所有文件夹（保留 annual_reports_pdf）？(y = 跳过, n = 清空): ") == False:
        clear_data_folder(data_dir)

        
    # ---------------------------
    # 1. PDF 清洗/格式化
    # ---------------------------
    pre_agent = PreprocessingAgent()
    overwrite = ask_for_overwrite_setting()
    pre_agent.run(overwrite)


    # ---------------------------
    # 2. LLM Agent
    # ---------------------------
    overwrite_all = ask_for_overwrite_setting(
        "LLM Agent: 是否覆盖已有结果文件？(y = 覆盖, n = 保留已有): "
    )
    skip_filter = False
    if overwrite_all:
        # 仅在用户选择覆盖时，才提示是否跳过 ESG filter
        skip_filter = ask_for_skip(
            "LLM Agent: 是否跳过 ESG filter？(y = 跳过, n = 执行 filter): "
        )

    # 调用 moonshot_agent 并传入两个布尔值
    moonshot_agent.run_moonshot_agent(overwrite_all_files=overwrite_all,
                                      skip_esg_filter=skip_filter)


    # ---------------------------
    # 3. NLP Agent
    # ---------------------------
    # NLP放在最后是因为当前的NLP lda建模输入文件绑定为LLM的中间输出文件
    if not ask_for_skip("是否跳过 NLP Agent？(y = 跳过, n = 执行): "):
        nlp_agent.main()
    else:
        print("[DEBUG] 已跳过 NLP Agent 流程。")

        
    # other_agent = OtherAgent()
    # other_agent.run()

if __name__ == "__main__":
    print("\n➡️  正在运行主控制器...")
    main()
    print("💡主任务已完成，开始清理残留__pychache__...")
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    clear_pycaches(project_root)
    print("🛁所有 __pycache__ 文件夹已清理完毕。\n")
