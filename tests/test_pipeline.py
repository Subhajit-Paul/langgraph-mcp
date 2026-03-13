import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

def make_tool(name="validate_code", desc="Validates code"):
    t = MagicMock()
    t.name = name
    t.description = desc
    return t


def make_mock_client(tools=None):
    client = MagicMock()
    client.get_tools.return_value = tools or [make_tool()]
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


PASSING_VALIDATION_JSON = json.dumps({
    "passed": True,
    "score": 92,
    "issues": [],
    "suggestions": ["Consider adding a README"],
})

FAILING_VALIDATION_JSON = json.dumps({
    "passed": False,
    "score": 45,
    "issues": ["Missing type annotations", "Bare except clause on line 12"],
    "suggestions": [
        "Add type hints to all function signatures",
        "Replace bare except with `except Exception as e`",
    ],
})


class TestState:
    def test_validation_result_fields(self):
        from src.state import ValidationResult
        v = ValidationResult(
            passed=True, score=95, issues=[], suggestions=[], raw_output="ok"
        )
        assert v["passed"] is True
        assert v["score"] == 95

    def test_pipeline_state_has_required_keys(self):
        from src.state import CodePipelineState
        # TypedDict — just verify keys exist on the type
        keys = CodePipelineState.__annotations__.keys()
        for k in ("user_request", "language", "generated_code",
                   "validation", "iteration", "max_iterations",
                   "messages", "final_code"):
            assert k in keys


class TestPrompts:
    def test_all_prompts_non_empty(self):
        from src.prompts import CODE_GEN_PROMPT, CODE_VALIDATE_PROMPT, CODE_REFINE_PROMPT
        for p in (CODE_GEN_PROMPT, CODE_VALIDATE_PROMPT, CODE_REFINE_PROMPT):
            assert len(p) > 50

    def test_each_prompt_has_react_steps(self):
        from src.prompts import CODE_GEN_PROMPT, CODE_VALIDATE_PROMPT, CODE_REFINE_PROMPT
        for p in (CODE_GEN_PROMPT, CODE_VALIDATE_PROMPT, CODE_REFINE_PROMPT):
            assert "Thought" in p
            assert "Action" in p
            assert "Final Answer" in p

    def test_validate_prompt_mentions_json(self):
        from src.prompts import CODE_VALIDATE_PROMPT
        assert "json" in CODE_VALIDATE_PROMPT.lower()
        assert "passed" in CODE_VALIDATE_PROMPT

    def test_refine_prompt_mentions_changelog(self):
        from src.prompts import CODE_REFINE_PROMPT
        assert "Changelog" in CODE_REFINE_PROMPT

    def test_legacy_system_prompt_alias(self):
        from src.prompts import SYSTEM_PROMPT, CODE_VALIDATE_PROMPT
        assert SYSTEM_PROMPT is CODE_VALIDATE_PROMPT

class TestPipelineHelpers:
    def test_extract_code_block_fenced(self):
        from src.pipeline import _extract_code_block
        text = "Here:\n```python\ndef foo(): pass\n```\nDone."
        assert _extract_code_block(text) == "def foo(): pass"

    def test_extract_code_block_fallback(self):
        from src.pipeline import _extract_code_block
        plain = "def foo(): pass"
        assert _extract_code_block(plain) == plain

    def test_parse_validation_json_passing(self):
        from src.pipeline import _parse_validation_json
        text = f"```json\n{PASSING_VALIDATION_JSON}\n```"
        result = _parse_validation_json(text)
        assert result["passed"] is True
        assert result["score"] == 92
        assert result["issues"] == []

    def test_parse_validation_json_failing(self):
        from src.pipeline import _parse_validation_json
        text = f"```json\n{FAILING_VALIDATION_JSON}\n```"
        result = _parse_validation_json(text)
        assert result["passed"] is False
        assert result["score"] == 45
        assert len(result["issues"]) == 2
        assert len(result["suggestions"]) == 2

    def test_parse_validation_json_invalid_falls_back(self):
        from src.pipeline import _parse_validation_json
        result = _parse_validation_json("this is not json at all")
        assert result["passed"] is False
        assert result["score"] == 0
        assert "Failed to parse" in result["issues"][0]

class TestRouting:
    def test_route_passes_when_validation_passes(self):
        from src.pipeline import route_after_validate
        from langgraph.graph import END
        state = {
            "validation": {"passed": True, "score": 90, "issues": [], "suggestions": [], "raw_output": ""},
            "iteration": 0,
            "max_iterations": 3,
        }
        assert route_after_validate(state) == END

    def test_route_refines_when_validation_fails(self):
        from src.pipeline import route_after_validate
        state = {
            "validation": {"passed": False, "score": 50, "issues": ["x"], "suggestions": [], "raw_output": ""},
            "iteration": 0,
            "max_iterations": 3,
        }
        assert route_after_validate(state) == "refine"

    def test_route_ends_at_max_iterations(self):
        from src.pipeline import route_after_validate
        from langgraph.graph import END
        state = {
            "validation": {"passed": False, "score": 30, "issues": ["x"], "suggestions": [], "raw_output": ""},
            "iteration": 3,
            "max_iterations": 3,
        }
        assert route_after_validate(state) == END


class TestGenerateNode:
    @pytest.mark.asyncio
    async def test_generate_node_extracts_code(self):
        from src.pipeline import make_generate_node
        from src.state import ValidationResult

        code_response = "```python\ndef add(a, b):\n    return a + b\n```"
        fake_agent = AsyncMock()
        fake_agent.ainvoke.return_value = {
            "messages": [AIMessage(content=code_response)]
        }

        with patch("src.pipeline.create_react_agent", return_value=fake_agent):
            node = make_generate_node(tools=[make_tool()], llm=MagicMock())
            result = await node({
                "user_request": "write an add function",
                "language": "python",
                "generated_code": "",
                "validation": ValidationResult(passed=False, score=0, issues=[], suggestions=[], raw_output=""),
                "iteration": 0,
                "max_iterations": 3,
                "messages": [],
                "final_code": "",
            })

        assert "def add(a, b):" in result["generated_code"]
        assert len(result["messages"]) == 2


class TestValidateNode:
    @pytest.mark.asyncio
    async def test_validate_node_parses_json(self):
        from src.pipeline import make_validate_node
        from src.state import ValidationResult

        val_response = f"Analysis done.\n```json\n{PASSING_VALIDATION_JSON}\n```"
        fake_agent = AsyncMock()
        fake_agent.ainvoke.return_value = {
            "messages": [AIMessage(content=val_response)]
        }

        with patch("src.pipeline.create_react_agent", return_value=fake_agent):
            node = make_validate_node(tools=[make_tool()], llm=MagicMock())
            result = await node({
                "user_request": "test",
                "language": "python",
                "generated_code": "def foo(): pass",
                "validation": ValidationResult(passed=False, score=0, issues=[], suggestions=[], raw_output=""),
                "iteration": 0,
                "max_iterations": 3,
                "messages": [],
                "final_code": "",
            })

        assert result["validation"]["passed"] is True
        assert result["validation"]["score"] == 92


class TestRefineNode:
    @pytest.mark.asyncio
    async def test_refine_node_increments_iteration(self):
        from src.pipeline import make_refine_node
        from src.state import ValidationResult

        refined_response = "```python\ndef foo(x: int) -> int:\n    return x\n```\n**Changelog:**\n| 1 | Missing type hints | Added |"
        fake_agent = AsyncMock()
        fake_agent.ainvoke.return_value = {
            "messages": [AIMessage(content=refined_response)]
        }

        with patch("src.pipeline.create_react_agent", return_value=fake_agent):
            node = make_refine_node(tools=[make_tool()], llm=MagicMock())
            result = await node({
                "user_request": "test",
                "language": "python",
                "generated_code": "def foo(x): return x",
                "validation": ValidationResult(
                    passed=False, score=60,
                    issues=["Missing type hints"],
                    suggestions=["Add type annotations"],
                    raw_output="",
                ),
                "iteration": 0,
                "max_iterations": 3,
                "messages": [],
                "final_code": "",
            })

        assert result["iteration"] == 1
        assert "int" in result["generated_code"]


class TestPipelineSmoke:
    @pytest.mark.asyncio
    async def test_pipeline_passes_on_first_validation(self):
        """If the generator produces good code, no refinement should happen."""
        from src.pipeline import build_pipeline
        from src.state import ValidationResult

        gen_agent = AsyncMock()
        gen_agent.ainvoke.return_value = {
            "messages": [AIMessage(content="```python\ndef add(a,b): return a+b\n```")]
        }
        val_agent = AsyncMock()
        val_agent.ainvoke.return_value = {
            "messages": [AIMessage(content=f"```json\n{PASSING_VALIDATION_JSON}\n```")]
        }

        call_count = {"n": 0}

        def agent_factory(*args, **kwargs):
            call_count["n"] += 1
            return gen_agent if call_count["n"] == 1 else val_agent

        with patch("src.pipeline.create_react_agent", side_effect=agent_factory):
            with patch("src.pipeline.get_llm", return_value=MagicMock()):
                pipeline = build_pipeline(tools=[make_tool()])

        initial = {
            "user_request": "add function",
            "language": "python",
            "generated_code": "",
            "validation": ValidationResult(passed=False, score=0, issues=[], suggestions=[], raw_output=""),
            "iteration": 0,
            "max_iterations": 3,
            "messages": [],
            "final_code": "",
        }
        result = await pipeline.ainvoke(initial)

        assert result["validation"]["passed"] is True
        assert result["iteration"] == 0   # no refinement needed

    @pytest.mark.asyncio
    async def test_pipeline_refines_once_then_passes(self):
        """Validate fails → refine → validate passes → END."""
        from src.pipeline import build_pipeline
        from src.state import ValidationResult

        gen_agent = AsyncMock()
        gen_agent.ainvoke.return_value = {
            "messages": [AIMessage(content="```python\ndef add(a,b): return a+b\n```")]
        }
        val_fail_agent = AsyncMock()
        val_fail_agent.ainvoke.return_value = {
            "messages": [AIMessage(content=f"```json\n{FAILING_VALIDATION_JSON}\n```")]
        }
        refine_agent = AsyncMock()
        refine_agent.ainvoke.return_value = {
            "messages": [AIMessage(content="```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```")]
        }
        val_pass_agent = AsyncMock()
        val_pass_agent.ainvoke.return_value = {
            "messages": [AIMessage(content=f"```json\n{PASSING_VALIDATION_JSON}\n```")]
        }

        agents = [gen_agent, val_fail_agent, refine_agent, val_pass_agent]
        call_count = {"n": 0}

        def agent_factory(*args, **kwargs):
            idx = min(call_count["n"], len(agents) - 1)
            call_count["n"] += 1
            return agents[idx]

        with patch("src.pipeline.create_react_agent", side_effect=agent_factory):
            with patch("src.pipeline.get_llm", return_value=MagicMock()):
                pipeline = build_pipeline(tools=[make_tool()])

        initial = {
            "user_request": "add function",
            "language": "python",
            "generated_code": "",
            "validation": ValidationResult(passed=False, score=0, issues=[], suggestions=[], raw_output=""),
            "iteration": 0,
            "max_iterations": 3,
            "messages": [],
            "final_code": "",
        }
        result = await pipeline.ainvoke(initial)

        assert result["validation"]["passed"] is True
        assert result["iteration"] == 1


@pytest.mark.integration
class TestPipelineIntegration:
    @pytest.mark.asyncio
    async def test_full_pipeline_python(self):
        from src.pipeline import run_pipeline
        state = await run_pipeline(
            "Write a function that reverses a string",
            language="python",
            max_iterations=2,
        )
        assert state["generated_code"]
        assert "def " in state["generated_code"]

    @pytest.mark.asyncio
    async def test_pipeline_respects_language(self):
        from src.pipeline import run_pipeline
        state = await run_pipeline(
            "Write a hello world function",
            language="typescript",
            max_iterations=1,
        )
        assert state["generated_code"]


def pytest_addoption(parser):
    parser.addoption("--run-integration", action="store_true", default=False)


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: requires live MCP server")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-integration"):
        skip = pytest.mark.skip(reason="Pass --run-integration to run")
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip)
