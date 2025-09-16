import asyncio
import json
import glob
import os
from typing import Any, Dict, List, Tuple
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from dataset.util import last_boxed_only_string
from math_equivalence import is_equiv


async def create_session(command: str, args: List[str]) -> tuple[ClientSession, AsyncExitStack]:
    server_params = StdioServerParameters(command=command, args=args, env=os.environ.copy())
    exit_stack: AsyncExitStack = AsyncExitStack()
    await exit_stack.__aenter__()
    stdio_transport = await exit_stack.enter_async_context(stdio_client(server_params))
    read, write = stdio_transport
    session = await exit_stack.enter_async_context(ClientSession(read, write))
    await session.initialize()
    return session, exit_stack


async def ensure_tools(session: ClientSession) -> Dict[str, Dict[str, Any]]:
    tools = {}
    tools_response = await session.list_tools()
    for item in tools_response:
        if isinstance(item, tuple) and item[0] == "tools":
            for tool in item[1]:
                tools[tool.name] = {
                    "description": tool.description,
                    "schema": tool.inputSchema,
                }
    return tools


async def call_tool(session: ClientSession, tool_name: str, arguments: Dict[str, Any]) -> Any:
    return await session.call_tool(tool_name, arguments)


def extract_equation_or_expression(problem_text: str) -> Tuple[str, str]:
    """
    朴素抽取：
    - 若包含 '=' 则调用 solve_equation
    - 否则尝试 basic_calculation（提取末尾可能的算式，失败则返回空）
    返回 (tool_name, payload)
    """
    text = problem_text.strip()
    if "=" in text:
        return ("solve_equation", text)
    # 简单启发：取最后一行作为表达式尝试
    last_line = text.splitlines()[-1].strip()
    if any(ch.isdigit() for ch in last_line) or any(op in last_line for op in ["+", "-", "*", "/", "^", "(", ")"]):
        return ("basic_calculation", last_line)
    return ("", "")


async def evaluate_mcp_over_math(json_glob: str | None, command: str, args: List[str], limit: int | None = None, parquet_glob: str | None = None) -> None:
    session, exit_stack = await create_session(command, args)
    try:
        tools = await ensure_tools(session)
        has_solve = "solve_equation" in tools
        has_basic = "basic_calculation" in tools

        total = 0
        correct = 0
        skipped = 0

        async def process_sample(problem_text: str, solution_text: str) -> None:
            nonlocal total, correct, skipped
            gold = last_boxed_only_string(solution_text)
            if gold is None:
                skipped += 1
                return
            tool_name, payload = extract_equation_or_expression(problem_text)
            if tool_name == "solve_equation" and has_solve:
                result = await call_tool(session, "solve_equation", {"equation": payload, "variable": "x"})
            elif tool_name == "basic_calculation" and has_basic:
                result = await call_tool(session, "basic_calculation", {"expression": payload})
            else:
                skipped += 1
                return
            model_out = str(result)
            def remove_boxed(s: str | None) -> str | None:
                if s is None:
                    return None
                if s.startswith("\\boxed{") and s.endswith("}"):
                    return s[len("\\boxed{"):-1]
                return s
            gold_clean = remove_boxed(gold)
            total += 1
            if is_equiv(model_out, gold_clean):
                correct += 1

        # 优先使用 parquet_glob
        if parquet_glob:
            try:
                import pyarrow.parquet as pq
            except Exception as e:
                raise RuntimeError("需要安装 pyarrow 才能读取 Parquet，请先 pip install pyarrow") from e
            parquet_files = sorted(glob.glob(parquet_glob, recursive=True))
            count = 0
            for pf in parquet_files:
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
                    if limit is not None and count >= limit:
                        break
                    problem_text = table.column(prob_col)[row_idx].as_py()
                    solution_text = table.column(sol_col)[row_idx].as_py()
                    # 跳过空样本
                    if not problem_text or not solution_text:
                        skipped += 1
                        continue
                    await process_sample(str(problem_text), str(solution_text))
                    count += 1
                if limit is not None and count >= limit:
                    break
        else:
            files = sorted(glob.glob(json_glob)) if json_glob else []
            if limit is not None:
                files = files[:limit]
            for fp in files:
                try:
                    with open(fp, "r", encoding="utf-8") as f:
                        data = json.load(f)
                except Exception:
                    skipped += 1
                    continue
                question: str = data.get("problem", "")
                solution: str = data.get("solution", "")
                await process_sample(question, solution)

        acc = (correct / total) if total else 0.0
        print(f"Total: {total}, Correct: {correct}, Skipped: {skipped}, Accuracy: {acc:.3f}")
    finally:
        try:
            await exit_stack.aclose()
        except Exception:
            pass


async def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--math_glob", required=False, help="例如 E:/MATH/test/*/*.json")
    parser.add_argument("--parquet_glob", required=False, help="例如 E:/MATH_parquet/**/*.parquet")
    parser.add_argument("--server", default="mathCalculator", help="servers_config.json中的key")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    # 读取 servers_config.json
    # 从 math/modeling/ 上溯至项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    cfg_path = os.path.join(project_root, "servers_config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    server_cfg = cfg["mcpServers"][args.server]
    command = server_cfg["command"]
    s_args = server_cfg["args"]

    asyncio.run(evaluate_mcp_over_math(args.math_glob, command, s_args, args.limit, args.parquet_glob))


if __name__ == "__main__":
    asyncio.run(main())


