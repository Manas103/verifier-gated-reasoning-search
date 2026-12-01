"""Verifier judgment parsing and gating logic.

The 8 judgments come from sampling the same instruct model 8 times at
temperature against a judge prompt (model_io.judge_batch); this module only
parses those raw strings into votes and decides acceptance. The verifier
never sees the oracle answer: it only sees the problem statement and the
candidate's own trace.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

VOTE_RE = re.compile(r"\b(YES|NO)\b", re.IGNORECASE)

JUDGE_PROMPT_TEMPLATE = (
    "You are grading a candidate solution to a math problem. You do not know "
    "the official answer; judge only whether the candidate's own reasoning "
    "and arithmetic are internally consistent and support its stated answer.\n\n"
    "Problem: {statement}\n\nCandidate solution:\n{trace}\n\n"
    'Reply on one line: either "YES" if the solution is correct and well '
    'justified, or "NO: <one short reason>" if it is not.'
)


@dataclass(frozen=True)
class Judgment:
    accept: bool
    reason: str


def build_judge_prompt(statement: str, trace: str) -> str:
    return JUDGE_PROMPT_TEMPLATE.format(statement=statement, trace=trace)


def parse_judgment(raw: str) -> Judgment:
    match = VOTE_RE.search(raw)
    if not match or match.group(1).upper() == "NO":
        reason = raw.split(":", 1)[1].strip() if ":" in raw else raw.strip()
        return Judgment(accept=False, reason=reason[:200] if reason else "no reason given")
    return Judgment(accept=True, reason="")


def parse_judgments(raw_votes: list[str]) -> list[Judgment]:
    return [parse_judgment(r) for r in raw_votes]


def accepted(judgments: list[Judgment], required_agreement: int) -> bool:
    return sum(1 for j in judgments if j.accept) >= required_agreement


def first_critique(judgments: list[Judgment]) -> str:
    for j in judgments:
        if not j.accept:
            return j.reason
    return ""
