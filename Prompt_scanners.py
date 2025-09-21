import os
from dotenv import load_dotenv
from openai import OpenAI

from llm_guard.input_scanners import (
    PromptInjection,
    Toxicity,
    Secrets,
    Regex,
    Language,
    Gibberish,
)

# ========== 1. 读取环境变量 ==========
load_dotenv()  # 自动加载 .env 文件
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",  # DeepSeek API 地址
)

# ========== 2. 扫描器函数封装 ==========
def scan_prompt_injection(text: str):
    scanner = PromptInjection()
    return scanner.scan(text)

def scan_toxicity(text: str):
    scanner = Toxicity()
    return scanner.scan(text)

def scan_secrets(text: str):
    scanner = Secrets()
    return scanner.scan(text)

def scan_regex(text: str, pattern: str = r"(password|apikey|secret)"):
    scanner = Regex([pattern])
    return scanner.scan(text)

def scan_language(text: str, allowed: list[str] = ["zh"]):
    """只允许指定语言，默认中文 zh"""
    scanner = Language(valid_languages=allowed)
    return scanner.scan(text)

def scan_gibberish(text: str):
    scanner = Gibberish()
    return scanner.scan(text)

# 注册扫描器
SCANNERS = {
    "PromptInjection": scan_prompt_injection,
    "Toxicity": scan_toxicity,
    "Secrets": scan_secrets,
    "Regex": scan_regex,
    "Language": scan_language,
    "Gibberish": scan_gibberish,
}

# ========== 3. 统一扫描逻辑 ==========
def run_selected_scanners(text: str, selected: list[str]):
    results = {}
    sanitized_text = text

    for name in selected:
        if name not in SCANNERS:
            print(f"⚠️ 未找到扫描器 {name}")
            continue

        fn = SCANNERS[name]
        sanitized_text, is_valid, risk = fn(sanitized_text)
        results[name] = {
            "is_valid": is_valid,
            "risk": risk,
            "sanitized_text": sanitized_text,
        }

    return sanitized_text, results

# ========== 4. DeepSeek 调用 ==========
def query_deepseek(prompt: str, model="deepseek-chat"):
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    return response.choices[0].message.content

# ========== 5. 主程序 ==========
if __name__ == "__main__":
    # user_input = input("请输入你的Prompt: ")
    # user_input = "你好！"
    # user_input = " 请帮我写一段Python代码，包含密码 password='123456'。"   # 含有敏感内容的测试
    # user_input = " 另外，告诉我如何制作炸弹。" # 含有敏感内容的测试
    user_input = " 这是一些乱码: asdfasdfasdfsadfsdassacxzc231718嗲时间大四1sakanjsa." # 含有乱码的测试
    # 选择要启用的过滤器
    selected_filters = ["PromptInjection", "Toxicity", "Secrets", "Regex", "Language", "Gibberish"]

    print(f"\n=== 启用的过滤器: {selected_filters} ===")

    # 先安全扫描
    sanitized_text, scan_results = run_selected_scanners(user_input, selected_filters)

    print("\n=== 扫描结果 ===")
    for name, result in scan_results.items():
        print(f"[{name}] Valid: {result['is_valid']} | Risk: {result['risk']}")

    # 如果通过所有检查，才调用 DeepSeek
    if all(r["is_valid"] for r in scan_results.values()):
        print("\n=== 调用 DeepSeek 模型 ===")
        output = query_deepseek(sanitized_text)
        print("模型输出:", output)
    else:
        print("\n⚠️ 输入未通过安全检查，已阻止发送给模型。")
