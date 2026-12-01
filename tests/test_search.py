import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from problems import Problem
from search import SearchConfig, judge_attempt, run_attempt, search_problem

P = Problem(id=1, family="word_multistep", statement="What is 3 plus 4?", answer=7)


class StubModel:
    """A deterministic stand-in for model_io.ChatModel. `respond` maps a
    single prompt string to a completion; token count is its word count."""

    def __init__(self, respond):
        self.respond = respond
        self.calls = []

    def generate_batch(self, messages, max_new_tokens, do_sample=True, temperature=0.8):
        self.calls.append(list(messages))
        completions = [self.respond(m) for m in messages]
        counts = [len(c.split()) for c in completions]
        return completions, counts


def test_accepts_on_first_attempt_when_all_judges_agree():
    def respond(prompt):
        if "Reply on one line" in prompt:
            return "YES"
        return "Answer: 7"

    model = StubModel(respond)
    cfg = SearchConfig(token_budget=10_000, refine_enabled=True)
    result = search_problem(model, P, cfg)
    assert result["accepted"] is True
    assert result["solved"] is True
    assert result["attempts_tried"] == 1
    assert len(result["logs"]) == 1


def test_refines_an_unanimously_rejected_attempt_until_accepted():
    def respond(prompt):
        if "Reply on one line" in prompt:
            return "YES" if "Answer: 7" in prompt else "NO: wrong final value"
        if "Revise your solution" in prompt:
            return "Answer: 7"
        return "Answer: 1"

    model = StubModel(respond)
    cfg = SearchConfig(token_budget=10_000, refine_enabled=True, max_refine_rounds=4)
    result = search_problem(model, P, cfg)
    assert result["accepted"] is True
    assert result["solved"] is True
    assert len(result["logs"]) == 2
    assert result["logs"][0].oracle_correct is False
    assert result["logs"][1].oracle_correct is True


def test_without_refinement_a_persistently_wrong_model_never_accepts():
    def respond(prompt):
        if "Reply on one line" in prompt:
            return "NO: wrong"
        return "Answer: 1"

    model = StubModel(respond)
    cfg = SearchConfig(token_budget=10_000, refine_enabled=False, max_attempts=5)
    result = search_problem(model, P, cfg)
    assert result["accepted"] is False
    assert result["attempts_tried"] == 5
    assert all(not log.oracle_correct for log in result["logs"])


def test_fixed_token_budget_caps_attempts_without_refinement():
    def respond(prompt):
        if "Reply on one line" in prompt:
            return "NO: wrong"
        return "Answer: 1 two three four five"  # 6 words -> 6 "tokens" per attempt

    model = StubModel(respond)
    cfg = SearchConfig(token_budget=15, refine_enabled=False, max_attempts=100)
    result = search_problem(model, P, cfg)
    assert result["tokens_used"] <= 18  # stops once the budget is crossed, not far past it
    assert result["attempts_tried"] in (2, 3)


def test_run_attempt_tool_first_executes_sandbox_and_feeds_output_back():
    def respond(prompt):
        if "Sandbox output" in prompt:
            return "Answer: 4"
        return "I'll compute it.\n```python\nprint(2 + 2)\n```"

    model = StubModel(respond)
    cfg = SearchConfig(token_budget=10_000, refine_enabled=False)
    trace, tokens = run_attempt(model, P, "tool_first", cfg)
    assert "[sandbox output: 4]" in trace
    assert "Answer: 4" in trace
    assert tokens > 0
    assert len(model.calls) == 2  # stage 1 then stage 2


def test_judge_attempt_calls_model_n_judges_times():
    def respond(prompt):
        return "YES"

    model = StubModel(respond)
    cfg = SearchConfig(token_budget=10_000, refine_enabled=False, n_judges=8)
    judgments, tokens = judge_attempt(model, P, "Answer: 7", cfg)
    assert len(judgments) == 8
    assert all(j.accept for j in judgments)
    assert len(model.calls[0]) == 8
