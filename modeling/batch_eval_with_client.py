import asyncio
import logging
import json
import os
import sys
import glob
from typing import List, Tuple

from dataset.util import last_boxed_only_string
from math_equivalence import is_equiv

# 确保从任意工作目录运行时，都能导入项目根下的模块
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import Configuration
from server import Server
from llm_client import LLMClient
from chat_session import ChatSession


async def init_chat_session() -> Tuple[ChatSession, list]:
    config = Configuration()
    server_config = config.load_config(os.path.join(PROJECT_ROOT, "servers_config.json"))
    servers = [Server(name, srv_config) for name, srv_config in server_config["mcpServers"].items()]
    llm_client = LLMClient(config.api_key, config.base_url)
    chat_session = ChatSession(servers, llm_client)

    # 初始化各服务器
    for server in chat_session.servers:
        await server.initialize()

    # 汇总工具
    all_tools = []
    for server in chat_session.servers:
        tools = await server.list_tools()
        all_tools.extend(tools)
    available_tools = [tool.format_for_llm() for tool in all_tools]

    # 与 ChatSession.start 中相同的 system prompt，确保触发数学工具
    system_message = """
你是一名智能助手，请根据用户的问题选择合适的工具。

🚨 重要规则：
[数学计算]：
1. 当用户提出任何数学计算问题时，必须立即调用数学计算服务器(mathCalculator)中的工具！
2. 数学问题包括：
   - 任何包含数字和运算符的表达式（如：2+3*4, sqrt(16), sin(pi/2)）
   - 方程求解（如：解方程 x^2-5x+6=0）
   - 微积分（如：求导数、积分）
   - 矩阵运算（如：矩阵乘法、求逆）
   - 统计分析（如：计算均值、标准差）
3. 对于数学问题，绝对不要自己计算或推理，必须调用数学工具！
4. 当用户说'计算'、'求解'、'求'等词时，优先考虑使用数学工具。

[本地搜索 localSearch]：
5. 当用户提出'搜索/查找/在哪/定位/grep/rg/正则/日志/文件名/路径/磁盘'等与文件或文本检索有关的请求时，应调用 localSearch 服务的 search_rg 工具。
6. 需要根据用户意图选择参数：
   - 内容搜索：提供 query，可选 glob/ignore_case/fixed_strings/word_regexp/hidden/max_filesize/threads/no_ignore 等。
   - 文件名搜索：设置 files_only=true，并提供 query（作为文件名片段）；可选 path 与 glob。
7. 当用户未提供路径且结果为空时，工具会自动尝试所有本地盘符，但可能耗时较长。

⚠️ 重要：当需要调用工具时，必须使用工具调用格式，不要返回 JSON 文本！
若不需要使用工具，请直接回复。

示例：
- 数学：用户'计算 2+3*4' → 调用 basic_calculation 工具
- 搜索：用户'在 E 盘找文件名包含 rustdesk 的文件' → 调用 search_rg 工具，参数 {query: "rustdesk", path: "E:/", files_only: true}
"""
    messages = [{"role": "system", "content": system_message}]
    return chat_session, [messages, available_tools]


async def run_batch(parquet_glob: str, limit: int = 50) -> None:
    try:
        import pyarrow.parquet as pq
    except Exception as e:
        raise RuntimeError("需要安装 pyarrow：pip install pyarrow") from e

    chat_session, init_bundle = await init_chat_session()
    try:
        messages_template, available_tools = init_bundle

        parquet_files = sorted(glob.glob(parquet_glob))
        total = 0
        correct = 0
        skipped = 0

        processed = 0
        for pf in parquet_files:
            if processed >= limit:
                break
            try:
                table = pq.read_table(pf)
            except Exception:
                continue

            cols = {name: i for i, name in enumerate(table.column_names)}
            prob_col = None
            sol_col = None
            for cand in ["problem", "question", "problem_text"]:
                if cand in cols:
                    prob_col = cand
                    break
            for cand in ["solution", "answer", "solution_text"]:
                if cand in cols:
                    sol_col = cand
                    break
            if prob_col is None or sol_col is None:
                continue

            num_rows = table.num_rows
            for row_idx in range(num_rows):
                if processed >= limit:
                    break
                problem_text = table.column(prob_col)[row_idx].as_py()
                solution_text = table.column(sol_col)[row_idx].as_py()
                if not problem_text or not solution_text:
                    skipped += 1
                    continue

                # 为每条样本复制 messages
                messages = [*messages_template]
                messages = [dict(m) for m in messages]  # 浅拷贝
                messages.append({"role": "user", "content": str(problem_text)})

                final_resp = await chat_session.get_final_response(messages, available_tools)
                model_out = final_resp.content if hasattr(final_resp, "content") else str(final_resp)

                gold = last_boxed_only_string(str(solution_text))
                def remove_boxed(s: str | None) -> str | None:
                    if s is None:
                        return None
                    if s.startswith("\\boxed{") and s.endswith("}"):
                        return s[len("\\boxed{"):-1]
                    return s
                gold_clean = remove_boxed(gold)

                total += 1
                is_correct = is_equiv(model_out, gold_clean)
                if is_correct:
                    correct += 1

                # 简短打印（每段最多200字符，去除换行）
                def short(txt: str | None) -> str:
                    if not txt:
                        return ""
                    return str(txt).replace("\n", " ")[:200]

                print("---------------- Sample", processed + 1, "----------------")
                print("题干:", short(problem_text))
                print("模型回复:", short(model_out))
                print("标准答案:", short(gold_clean))
                print("是否正确:", is_correct)
                print("-------------------------------------------")

                processed += 1

        acc = (correct / total) if total else 0.0
        print(f"Total: {total}, Correct: {correct}, Skipped: {skipped}, Accuracy: {acc:.3f}")
    finally:
        # 尝试清理，兼容 anyio/asyncio 取消域异常
        try:
            await chat_session.cleanup_servers()
        except BaseException:
            pass


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet_glob", required=True, help="例如 E:/yanjiusheng/mcp_client_chatbot/dataset/competition_math/data/*.parquet")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    asyncio.run(run_batch(args.parquet_glob, args.limit))


if __name__ == "__main__":
    main()


