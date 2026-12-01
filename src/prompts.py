"""Four prompt templates for the same underlying problem. Only 'tool_first'
instructs the model to use the sandbox; the other three are plain reasoning
styles, so tool use is the model's choice under a 'tool_first' framing, not
a forced branch in the harness.
"""
from __future__ import annotations

from problems import Problem

TEMPLATES = ("direct", "cot", "tool_first", "self_check")

_SUFFIX = 'End your reply with a final line of the exact form "Answer: <integer>".'


def build_prompt(problem: Problem, template: str) -> str:
    if template == "direct":
        return f"{problem.statement} Give only the final answer. {_SUFFIX}"
    if template == "cot":
        return f"{problem.statement} Think step by step, showing your work, then give the final answer. {_SUFFIX}"
    if template == "tool_first":
        return (
            f"{problem.statement} You may write ONE fenced ```python``` code "
            "block to compute any value exactly; its printed output will be "
            "given back to you before you finish. Use it if the arithmetic is "
            f"large or error-prone by hand. {_SUFFIX}"
        )
    if template == "self_check":
        return (
            f"{problem.statement} Think step by step, then restate your "
            f"computation once to double-check it before answering. {_SUFFIX}"
        )
    raise ValueError(f"unknown template: {template}")


def build_refinement_prompt(problem: Problem, prior_trace: str, critique: str) -> str:
    return (
        f"Original problem: {problem.statement}\n\n"
        f"Your previous attempt:\n{prior_trace}\n\n"
        f"A reviewer rejected it for this reason: {critique}\n\n"
        f"Revise your solution taking the critique into account. {_SUFFIX}"
    )
