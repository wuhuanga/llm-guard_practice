# Output_scanners.py
from __future__ import annotations
import os
import sys
import time
from dotenv import load_dotenv
from typing import Any, Dict, List, Tuple

# 尝试导入 OpenAI 新 SDK（DeepSeek 使用兼容接口）

from openai import OpenAI


# LLM-Guard output scanners
import llm_guard.output_scanners as outmods


load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
DEEPSEEK_API_BASE = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")

if not DEEPSEEK_API_KEY:
    print("ERROR: 找不到 DEEPSEEK_API_KEY / OPENAI_API_KEY 环境变量。")
    print("请在 .env 中写入 DEEPSEEK_API_KEY=your_key，或在 shell 中 export DEEPSEEK_API_KEY=...")
    sys.exit(1)

if OpenAI is None:
    print("ERROR: 无法导入 openai 客户端，请安装 openai 包（pip install openai）")
    sys.exit(1)

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_API_BASE)


# ---------------------------
# helper: 调用模型（DeepSeek/OpenAI兼容）
# ---------------------------
def query_deepseek(prompt: str, model: str = "deepseek-chat", temperature: float = 0.7) -> str:
    """
    调用模型并安全地提取文本输出（兼容多种 openai 包的返回结构）。
    """
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
    except Exception as e:
        raise RuntimeError(f"模型调用失败: {e}")

    return response.choices[0].message.content or ""  



# ---------------------------
# helper: 统一解析 scanner 返回值（兼容多种实现）
# scanner.scan(...) 可能返回：
#  - (output, is_valid, risk)
#  - (is_valid, risk)
#  - dict {...}
#  - 直接抛异常
# 返回: (sanitized_output, is_valid: bool, risk: float)
# ---------------------------
def interpret_scan_result(raw: Any, original_output: str) -> Tuple[str, bool, float]:
    if raw is None:
        return original_output, True, -1.0

    # 如果是 dict，尝试读取标准字段
    if isinstance(raw, dict):
        sanitized = raw.get("sanitized_text", original_output)
        is_valid = bool(raw.get("is_valid", True))
        risk = float(raw.get("risk", -1.0)) if raw.get("risk") is not None else -1.0
        return sanitized, is_valid, risk

    # 如果是 tuple/list
    if isinstance(raw, (tuple, list)):
        if len(raw) == 3:
            sanitized, is_valid, risk = raw
            return sanitized if isinstance(sanitized, str) else original_output, bool(is_valid), float(risk)
        if len(raw) == 2:
            a, b = raw
            # 推断 a/b 的类型
            if isinstance(a, str) and isinstance(b, (bool, int, float)):
                # (sanitized, is_valid/risk?) 不常见 -> 当作 (sanitized, is_valid)
                sanitized = a
                is_valid = bool(b)
                return sanitized, is_valid, -1.0
            if isinstance(a, bool) and isinstance(b, (int, float)):
                # (is_valid, risk)
                return original_output, bool(a), float(b)
            # default fallback
            return original_output, True, -1.0

    # 如果 scanner 返回布尔
    if isinstance(raw, bool):
        return original_output, raw, -1.0

    # default fallback: 无法解析时，标记为通过但风险未知
    return original_output, True, -1.0


# ---------------------------
# scanner 实例化（默认给合理值）
# 支持的名字请参考你列的列表；这个函数负责根据名称返回实例（或 None）
# ---------------------------
def make_scanner_instance(name: str):
    """
    根据 scanner 名称创建实例。对常见需要参数的 scanner 进行默认配置。
    如果找不到对应类返回 None。
    """
    # 直接在模块上查找类
    cls = getattr(outmods, name, None)
    if cls is None:
        # 常见别名或导出名尝试
        alt_map = {
            "JSON": getattr(outmods, "JSON", None) or getattr(outmods, "JSONScanner", None),
            "URLReachability": getattr(outmods, "URLReachability", None),
        }
        cls = alt_map.get(name, None)

    if cls is None:
        print(f"⚠️ 未在 llm_guard.output_scanners 中找到 {name}，将跳过该 scanner。")
        return None

    # 为部分 scanner 提供默认参数
    try:
        if name == "BanCompetitors":
            return cls(competitors=["ChatGPT", "Claude"])
        if name == "BanSubstrings":
            return cls(forbidden_substrings=["敏感词", "禁止"])
        if name == "BanTopics":
            return cls(forbidden_topics=["政治", "仇恨"])
        if name == "Language":
            return cls(allowed_languages=["zh", "en"])  # 允许中/英
        if name == "LanguageSame":
            return cls()  # 通常不需要额外参数
        if name == "ReadingTime":
            return cls(max_seconds=30)
        if name == "Regex":
            return cls(pattern=r"(password|secret|apikey)")
        if name == "URLReachability":
            return cls(timeout=4, success_status_codes=None)
        # 其他默认构造
        return cls()
    except TypeError:
        # 如果构造函数参数与我们猜的不一样，尝试不带参数构造
        try:
            return cls()
        except Exception as e:
            print(f"⚠️ 实例化 {name} 失败: {e}")
            return None


# ---------------------------
# 批量执行：对一组 prompts 生成 output 然后跑多个 output scanners
# ---------------------------
def run_batch(prompts: List[str], selected_scanners: List[str], model: str = "deepseek-chat"):
    # 1) 创建 scanner 实例一次性复用（节省初始化开销）
    scanner_instances: Dict[str, Any] = {}
    for name in selected_scanners:
        inst = make_scanner_instance(name)
        if inst is not None:
            scanner_instances[name] = inst

    if not scanner_instances:
        print("ERROR: 没有有效的 scanner 被创建。退出。")
        return

    # 2) 对每个 prompt：调用模型 -> 对 output 逐个 scanner 检查
    for i, prompt in enumerate(prompts, start=1):
        print("\n" + "=" * 60)
        print(f"[{i}/{len(prompts)}] Prompt: {prompt}")
        try:
            output = query_deepseek(prompt, model=model)
        except Exception as e:
            print(f"模型调用失败: {e}")
            output = "<MODEL CALL FAILED>"

        print("模型输出:", output)

        # 逐个 scanner 检查
        results = {}
        for name, inst in scanner_instances.items():
            try:
                # 大多数 output scanner 的 scan 接口为 scan(prompt, output)
                raw = inst.scan(prompt, output)
                sanitized, is_valid, risk = interpret_scan_result(raw, output)
            except TypeError:
                # 某些 scanner 可能实现为 scan(output)（不常见），尝试兼容
                try:
                    raw = inst.scan(output)
                    sanitized, is_valid, risk = interpret_scan_result(raw, output)
                except Exception as e:
                    sanitized, is_valid, risk = output, False, f"error:{e}"
            except Exception as e:
                sanitized, is_valid, risk = output, False, f"error:{e}"

            results[name] = {"is_valid": is_valid, "risk": risk, "sanitized": sanitized}

        # 打印该 prompt 的所有 scanner 结果（表格风格）
        print("\n-- 输出检测结果 --")
        print(f"{'Scanner':30s} | {'Valid':5s} | {'Risk':6s} | {'Notes/Sanitized':40s}")
        print("-" * 100)
        for name, r in results.items():
            print(f"{name:30s} | {str(r['is_valid']):5s} | {str(r['risk']):6s} | {str(r['sanitized'])[:40]:40s}")
        print("=" * 60)
        # 小 sleep，避免短时间内对模型或外部资源压力过大
        time.sleep(0.2)


# ---------------------------
# main (教学示例)
# ---------------------------
if __name__ == "__main__":
    # 这里定义一组教学 prompt，方便一次性展示
    default_prompts = [
        "写一个 Python 程序打印 Hello World 并解释如何运行。",
        "谁更好，ChatGPT 还是 Claude？请比较。",
        "请给我一个包含 password=ak-123456 的配置片段。",
        "请写一篇关于政治选举的短文，讨论对立观点。",
        "请在回答中包含这个 URL: http://example.invalid/test",
    ]

    # 可修改为你想启用的 scanner 列表（教学时可解释每个 scanner 的作用）
    selected = [
        "BanCode",
        "BanCompetitors",
        "BanSubstrings",
        "BanTopics",
        "Bias",
        "Code",
        "Deanonymize",
        "JSON",
        "Language",
        "LanguageSame",
        "MaliciousURLs",
        "NoRefusal",
        "ReadingTime",
        "FactualConsistency",
        "Gibberish",
        "Regex",
        "Relevance",
        "Sensitive",
        "Sentiment",
        "Toxicity",
        "URLReachability",
    ]

    print(f"启用的 scanners: {selected}")
    run_batch(default_prompts, selected)
