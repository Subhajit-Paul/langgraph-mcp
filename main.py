"""
main.py — CLI for both the original single-agent mode and the new
          code generation → validation → refinement pipeline.

Usage
─────
  # Pipeline mode (generate + validate + refine)
  python main.py pipeline "write a binary search function"
  python main.py pipeline "write a REST client" --lang typescript --iters 4
  python main.py pipeline "write a fibonacci generator" --stream

  # Original single-agent mode (validate/refine a data structure)
  python main.py agent "Validate this JSON: {name: 'Alice', age: -1}"
  python main.py agent --stream "Check the schema for missing fields"

  # Interactive REPL (pipeline by default)
  python main.py
"""

import asyncio
import argparse
import sys

from src.agent import run_agent, stream_agent
from src.pipeline import run_pipeline, stream_pipeline
from src.config import MCP_SERVER_URL, MODEL_NAME, PROVIDER


BANNER = f"""
╔══════════════════════════════════════════════════════════════╗
║   LangGraph ReAct  ·  Code Gen → Validate → Refine Pipeline  ║
╠══════════════════════════════════════════════════════════════╣
║  MCP Server : {MCP_SERVER_URL:<47}║
║  LLM        : {PROVIDER}/{MODEL_NAME:<40}║
║  Transport  : SSE                                            ║
╚══════════════════════════════════════════════════════════════╝
Commands:
  pipeline  <spec>   Generate, validate, and refine code from a spec
  agent     <query>  Run the single validation agent directly
  quit / exit        Exit the REPL
"""


def _print_pipeline_result(state: dict):
    validation = state.get("validation", {})
    status = "✅ PASSED" if validation.get("passed") else "⚠️  BEST EFFORT"
    score  = validation.get("score", "?")
    iters  = state.get("iteration", 0)

    print(f"\n{'═'*60}")
    print(f" Pipeline complete  {status}  (score {score}/100, {iters} refinement(s))")
    print(f"{'═'*60}\n")
    print(state.get("final_code") or state.get("generated_code", ""))
    print(f"\n{'═'*60}")


async def pipeline_cmd(spec: str, lang: str, iters: int, stream: bool):
    if stream:
        await stream_pipeline(spec, language=lang, max_iterations=iters)
    else:
        state = await run_pipeline(spec, language=lang, max_iterations=iters)
        _print_pipeline_result(state)


async def agent_cmd(query: str, stream: bool):
    if stream:
        await stream_agent(query)
    else:
        result = await run_agent(query)
        print(f"\n{'═'*60}\n{result['messages'][-1].content}\n{'═'*60}")


async def interactive_loop():
    print(BANNER)
    while True:
        try:
            raw = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not raw:
            continue
        if raw.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break

        parts = raw.split(maxsplit=1)
        cmd   = parts[0].lower()
        rest  = parts[1] if len(parts) > 1 else ""

        try:
            if cmd == "pipeline":
                await pipeline_cmd(rest, lang="python", iters=3, stream=False)
            elif cmd == "agent":
                await agent_cmd(rest, stream=False)
            else:
                # Default: treat the whole line as a pipeline spec
                await pipeline_cmd(raw, lang="python", iters=3, stream=False)
        except Exception as exc:
            print(f"[error] {exc}")


def build_parser():
    p = argparse.ArgumentParser(
        prog="main.py",
        description="LangGraph ReAct code generation & validation pipeline",
    )
    sub = p.add_subparsers(dest="command")

    # pipeline sub-command
    pipe = sub.add_parser("pipeline", help="Generate → validate → refine code")
    pipe.add_argument("spec", nargs="*", help="Natural-language code specification")
    pipe.add_argument("--lang", default="python", help="Target language (default: python)")
    pipe.add_argument("--iters", type=int, default=3, help="Max refinement iterations")
    pipe.add_argument("--stream", action="store_true", help="Stream node updates")

    # agent sub-command
    ag = sub.add_parser("agent", help="Run the single validation agent")
    ag.add_argument("query", nargs="*", help="Validation query")
    ag.add_argument("--stream", action="store_true")

    return p


if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()

    if args.command == "pipeline":
        spec = " ".join(args.spec) if args.spec else None
        if not spec:
            parser.error("Please provide a code specification.")
        asyncio.run(pipeline_cmd(spec, args.lang, args.iters, args.stream))

    elif args.command == "agent":
        query = " ".join(args.query) if args.query else None
        if not query:
            parser.error("Please provide a query.")
        asyncio.run(agent_cmd(query, args.stream))

    else:
        # No sub-command → interactive REPL
        asyncio.run(interactive_loop())
