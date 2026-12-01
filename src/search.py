"""The verifier-gated search loop. Takes any object exposing
`generate_batch(messages, max_new_tokens, do_sample, temperature) ->
(completions, token_counts)` (model_io.ChatModel in production, a
deterministic stub in tests), so the control flow is testable without a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import oracle
import prompts
import sandbox
import verifier


@dataclass
class SearchConfig:
    token_budget: int
    refine_enabled: bool
    max_refine_rounds: int = 4
    max_attempts: int = 16
    required_agreement: int = 8
    n_judges: int = 8
    solve_max_new_tokens: int = 220
    tool_stage1_tokens: int = 140
    tool_stage2_tokens: int = 100
    judge_max_new_tokens: int = 24


@dataclass
class AttemptLog:
    template: str
    trace: str
    judgments: list
    oracle_correct: bool
    refine_round: int


def run_attempt(model, problem, template: str, cfg: SearchConfig) -> tuple[str, int]:
    prompt_text = prompts.build_prompt(problem, template)
    if template == "tool_first":
        completions, counts = model.generate_batch([prompt_text], cfg.tool_stage1_tokens, do_sample=True)
        stage1, t1 = completions[0], counts[0]
        code = sandbox.extract_code_block(stage1)
        if code is not None:
            ok, output = sandbox.run_sandboxed(code)
            followup = (
                prompt_text + "\n\n" + stage1
                + f"\n\nSandbox output ({'ok' if ok else 'error'}): {output}\n\nNow finish:"
            )
            completions2, counts2 = model.generate_batch([followup], cfg.tool_stage2_tokens, do_sample=True)
            stage2, t2 = completions2[0], counts2[0]
            return stage1 + f"\n[sandbox output: {output}]\n" + stage2, t1 + t2
        return stage1, t1
    completions, counts = model.generate_batch([prompt_text], cfg.solve_max_new_tokens, do_sample=True)
    return completions[0], counts[0]


def judge_attempt(model, problem, trace: str, cfg: SearchConfig) -> tuple[list, int]:
    judge_prompt = verifier.build_judge_prompt(problem.statement, trace)
    raws, counts = model.generate_batch(
        [judge_prompt] * cfg.n_judges, cfg.judge_max_new_tokens, do_sample=True, temperature=0.8
    )
    return verifier.parse_judgments(raws), sum(counts)


def search_problem(model, problem, cfg: SearchConfig) -> dict:
    tokens_used = 0
    judge_tokens_used = 0
    logs: list[AttemptLog] = []
    attempts_tried = 0
    solved_at = None
    ti = 0
    while attempts_tried < cfg.max_attempts and tokens_used < cfg.token_budget:
        template = prompts.TEMPLATES[ti % len(prompts.TEMPLATES)]
        ti += 1
        trace, used = run_attempt(model, problem, template, cfg)
        tokens_used += used
        round_idx = 0
        while True:
            judgments, jt = judge_attempt(model, problem, trace, cfg)
            judge_tokens_used += jt
            logs.append(AttemptLog(template, trace, judgments, oracle.is_correct(problem, trace), round_idx))
            if solved_at is None and verifier.accepted(judgments, cfg.required_agreement):
                solved_at = len(logs) - 1
            if solved_at is not None:
                break
            if not cfg.refine_enabled or round_idx >= cfg.max_refine_rounds or tokens_used >= cfg.token_budget:
                break
            critique = verifier.first_critique(judgments)
            refine_prompt = prompts.build_refinement_prompt(problem, trace, critique)
            completions, counts = model.generate_batch([refine_prompt], cfg.solve_max_new_tokens, do_sample=True)
            trace, used = completions[0], counts[0]
            tokens_used += used
            round_idx += 1
        attempts_tried += 1
        if solved_at is not None:
            break
    return {
        "problem_id": problem.id,
        "accepted": solved_at is not None,
        "solved": solved_at is not None and logs[solved_at].oracle_correct,
        "attempts_tried": attempts_tried,
        "tokens_used": tokens_used,
        "judge_tokens_used": judge_tokens_used,
        "logs": logs,
    }
