from __future__ import annotations

from typing import Annotated
from typing_extensions import TypedDict

from langgraph.graph.message import add_messages


class ValidationResult(TypedDict):
    """Structured result produced by the Validate node."""
    passed: bool                      # True  → skip refinement
    score: int                        # 0-100 quality score
    issues: list[str]                 # list of issue descriptions
    suggestions: list[str]            # actionable fix suggestions
    raw_output: str                   # full text from the validator agent


class CodePipelineState(TypedDict):
    """
    Single source of truth for the entire generate → validate → refine pipeline.

    Fields
    ------
    user_request    : Original natural-language request from the user.
    language        : Target programming language (e.g. "python", "typescript").
    generated_code  : Latest version of the generated/refined code.
    validation      : Latest structured validation result.
    iteration       : How many validate→refine cycles have run.
    max_iterations  : Hard cap on refinement loops (prevents infinite cycling).
    messages        : Full message history (auto-merged by LangGraph).
    final_code      : Set once the pipeline terminates; mirrors generated_code.
    """
    user_request:   str
    language:       str
    generated_code: str
    validation:     ValidationResult
    iteration:      int
    max_iterations: int
    messages:       Annotated[list, add_messages]
    final_code:     str
