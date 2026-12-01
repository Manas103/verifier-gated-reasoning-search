"""Deterministic answer oracle. Used only to audit the search loop's
accept/reject decisions after the fact; never consulted by the verifier,
the solver, or the refinement step.
"""
from __future__ import annotations

import re

from problems import Problem

ANSWER_RE = re.compile(r"Answer\s*:\s*(-?\d+)", re.IGNORECASE)


def parse_final_answer(trace_text: str) -> int | None:
    """Return the last 'Answer: <int>' occurrence in a trace, or None."""
    matches = ANSWER_RE.findall(trace_text)
    if not matches:
        return None
    return int(matches[-1])


def is_correct(problem: Problem, trace_text: str) -> bool:
    parsed = parse_final_answer(trace_text)
    return parsed is not None and parsed == problem.answer
