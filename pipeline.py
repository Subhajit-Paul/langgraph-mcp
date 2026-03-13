from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, AIMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent

from src.config import MCP_SERVER_URL, get_llm
from src.prompts import CODE_GEN_PROMPT, CODE_VALIDATE_PROMPT, CODE_REFINE_PROMPT
from src.state import CodePipelineState, ValidationResult

def _extract_code_block(text: str) -> str:
    """Pull the first fenced code block out of a markdown-ish string."""
    match = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def _parse_validation_json(text: str) -> ValidationResult:
    """
    Extract the JSON validation report from the validator's final answer.
    Falls back to a safe default if parsing fails.
    """
    match = re.search(r"```json\s*(.*?)```", text, re.DOTALL)
    if match:
        raw = match.group(1).strip()
    else:
        # Try to find a bare JSON object
        match = re.search(r"\{.*\}", text, re.DOTALL)
        raw = match.group(0) if match else "{}"

    try:
        data = json.loads(raw)
        return ValidationResult(
            passed=bool(data.get("passed", False)),
            score=int(data.get("score", 0)),
            issues=list(data.get("issues", [])),
            suggestions=list(data.get("suggestions", [])),
            raw_output=text,
        )
    except (json.JSONDecodeError, KeyError):
        return ValidationResult(
            passed=False,
            score=0,
            issues=["Failed to parse validation report"],
            suggestions=["Re-run validation"],
            raw_output=text,
        )


def _fmt_validation(v: ValidationResult) -> str:
    """Human-readable summary of a ValidationResult."""
    status = "PASSED" if v["passed"] else "FAILED"
    lines = [
        f"Status : {status}  (score {v['score']}/100)",
        f"Issues : {len(v['issues'])}",
    ]
    for i, issue in enumerate(v["issues"], 1):
        lines.append(f"  {i}. {issue}")
    if v["suggestions"]:
        lines.append("Suggestions:")
        for s in v["suggestions"]:
            lines.append(f"  • {s}")
    return "\n".join(lines)


# nodes

def make_generate_node(tools: list, llm: Any):
    """
    Returns an async function that acts as the 'generate' graph node.
    Calls a ReAct agent to write code from the user request.
    """
    agent = create_react_agent(model=llm, tools=tools, state_modifier=CODE_GEN_PROMPT)

    async def generate_node(state: CodePipelineState) -> dict:
        print(f"\n{'─'*60}")
        print("[generate] 🖊  Generating code …")

        prompt = (
            f"Write {state['language']} code for the following specification:\n\n"
            f"{state['user_request']}"
        )
        result = await agent.ainvoke({"messages": [HumanMessage(content=prompt)]})
        response_text = result["messages"][-1].content
        code = _extract_code_block(response_text)

        print(f"[generate] Done. ({len(code.splitlines())} lines)")
        return {
            "generated_code": code,
            "messages": [
                HumanMessage(content=prompt, name="generate_input"),
                AIMessage(content=response_text, name="generate_output"),
            ],
        }

    return generate_node


def make_validate_node(tools: list, llm: Any):
    """
    Returns an async function that acts as the 'validate' graph node.
    Calls a ReAct agent with MCP tools to audit the current code.
    """
    agent = create_react_agent(
        model=llm, tools=tools, state_modifier=CODE_VALIDATE_PROMPT
    )

    async def validate_node(state: CodePipelineState) -> dict:
        iteration = state.get("iteration", 0)
        print(f"\n{'─'*60}")
        print(f"[validate] 🔍 Validating code (iteration {iteration}) …")

        prompt = (
            f"Validate the following {state['language']} code and produce "
            f"a JSON report as specified:\n\n"
            f"```{state['language']}\n{state['generated_code']}\n```"
        )
        result = await agent.ainvoke({"messages": [HumanMessage(content=prompt)]})
        response_text = result["messages"][-1].content
        validation = _parse_validation_json(response_text)

        print(f"[validate] {_fmt_validation(validation)}")
        return {
            "validation": validation,
            "messages": [
                HumanMessage(content=prompt, name="validate_input"),
                AIMessage(content=response_text, name="validate_output"),
            ],
        }

    return validate_node


def make_refine_node(tools: list, llm: Any):
    """
    Returns an async function that acts as the 'refine' graph node.
    Calls a ReAct agent to fix the issues found during validation.
    """
    agent = create_react_agent(
        model=llm, tools=tools, state_modifier=CODE_REFINE_PROMPT
    )

    async def refine_node(state: CodePipelineState) -> dict:
        iteration = state.get("iteration", 0) + 1
        validation = state["validation"]
        print(f"\n{'─'*60}")
        print(f"[refine]   🔧 Refining code (iteration {iteration}) …")

        issues_block = "\n".join(f"- {i}" for i in validation["issues"])
        suggestions_block = "\n".join(f"- {s}" for s in validation["suggestions"])

        prompt = (
            f"Refine the following {state['language']} code.\n\n"
            f"**Current code:**\n"
            f"```{state['language']}\n{state['generated_code']}\n```\n\n"
            f"**Validation report (iteration {iteration}):**\n"
            f"Score: {validation['score']}/100\n\n"
            f"Issues:\n{issues_block}\n\n"
            f"Suggestions:\n{suggestions_block}\n\n"
            f"Produce the complete corrected code and a changelog table."
        )
        result = await agent.ainvoke({"messages": [HumanMessage(content=prompt)]})
        response_text = result["messages"][-1].content
        refined_code = _extract_code_block(response_text)

        print(f"[refine]   Done. ({len(refined_code.splitlines())} lines)")
        return {
            "generated_code": refined_code,
            "iteration": iteration,
            "messages": [
                HumanMessage(content=prompt, name="refine_input"),
                AIMessage(content=response_text, name="refine_output"),
            ],
        }

    return refine_node


# routing logic

def route_after_validate(state: CodePipelineState) -> str:
    """
    Decide whether to refine or terminate after a validation run.

    Returns "refine" or "__end__".
    """
    validation = state.get("validation", {})
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 3)

    if validation.get("passed"):
        print(f"\n[router]  Validation passed — pipeline complete.")
        return END

    if iteration >= max_iterations:
        print(
            f"\n[router]   Max iterations ({max_iterations}) reached — "
            "returning best effort code."
        )
        return END

    print(f"\n[router]  Validation failed — routing to refine (iter {iteration+1}/{max_iterations}).")
    return "refine"


# graph builder

def build_pipeline(tools: list) -> StateGraph:
    """
    Assemble the full generate → validate → (refine →)* END graph.

    Args:
        tools: List of LangChain tools loaded from the MCP server.

    Returns:
        A compiled LangGraph StateGraph ready for ainvoke / astream.
    """
    llm = get_llm()

    generate_node = make_generate_node(tools, llm)
    validate_node = make_validate_node(tools, llm)
    refine_node   = make_refine_node(tools, llm)

    graph = StateGraph(CodePipelineState)

    graph.add_node("generate", generate_node)
    graph.add_node("validate", validate_node)
    graph.add_node("refine",   refine_node)

    graph.set_entry_point("generate")
    graph.add_edge("generate", "validate")

    graph.add_conditional_edges(
        "validate",
        route_after_validate,
        {"refine": "refine", END: END},
    )

    graph.add_edge("refine", "validate")

    return graph.compile()


# public run helpers

async def run_pipeline(
    user_request: str,
    language: str = "python",
    max_iterations: int = 3,
) -> CodePipelineState:
    """
    Connect to MCP, build the pipeline, and run it to completion.

    Returns the final CodePipelineState (includes generated_code + validation).
    """
    mcp_config = {
        "validation_server": {
            "url": MCP_SERVER_URL,
            "transport": "sse",
        }
    }

    async with MultiServerMCPClient(mcp_config) as client:
        tools = client.get_tools()
        if not tools:
            raise RuntimeError(f"No tools found from MCP server at {MCP_SERVER_URL}.")

        print(f"[pipeline] Loaded {len(tools)} MCP tool(s): {[t.name for t in tools]}")

        pipeline = build_pipeline(tools)

        initial_state: CodePipelineState = {
            "user_request":   user_request,
            "language":       language,
            "generated_code": "",
            "validation":     ValidationResult(
                passed=False, score=0, issues=[], suggestions=[], raw_output=""
            ),
            "iteration":      0,
            "max_iterations": max_iterations,
            "messages":       [],
            "final_code":     "",
        }

        final_state = await pipeline.ainvoke(initial_state)

    # Promote generated_code → final_code for easy access
    final_state["final_code"] = final_state["generated_code"]
    return final_state


async def stream_pipeline(
    user_request: str,
    language: str = "python",
    max_iterations: int = 3,
):
    """
    Stream pipeline node updates, printing each step as it completes.
    """
    mcp_config = {
        "validation_server": {
            "url": MCP_SERVER_URL,
            "transport": "sse",
        }
    }

    async with MultiServerMCPClient(mcp_config) as client:
        tools = client.get_tools()
        if not tools:
            raise RuntimeError(f"No tools found from MCP server at {MCP_SERVER_URL}.")

        pipeline = build_pipeline(tools)

        initial_state: CodePipelineState = {
            "user_request":   user_request,
            "language":       language,
            "generated_code": "",
            "validation":     ValidationResult(
                passed=False, score=0, issues=[], suggestions=[], raw_output=""
            ),
            "iteration":      0,
            "max_iterations": max_iterations,
            "messages":       [],
            "final_code":     "",
        }

        async for event in pipeline.astream(initial_state, stream_mode="updates"):
            for node_name, node_state in event.items():
                print(f"\n[stream:{node_name}] state keys updated: "
                      f"{[k for k, v in node_state.items() if v]}")
