import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prompts import TEMPLATES, build_prompt, build_refinement_prompt
from problems import Problem

P = Problem(id=1, family="modpow", statement="Compute 2^10 mod 7.", answer=2)


def test_all_templates_build_and_include_answer_suffix():
    for t in TEMPLATES:
        prompt = build_prompt(P, t)
        assert P.statement in prompt
        assert "Answer: <integer>" in prompt


def test_only_tool_first_mentions_sandbox():
    assert "python" in build_prompt(P, "tool_first").lower()
    for t in ("direct", "cot", "self_check"):
        assert "```python" not in build_prompt(P, t)


def test_unknown_template_raises():
    try:
        build_prompt(P, "nope")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_refinement_prompt_embeds_prior_trace_and_critique():
    prompt = build_refinement_prompt(P, "Answer: 3", "arithmetic error")
    assert "Answer: 3" in prompt
    assert "arithmetic error" in prompt
    assert P.statement in prompt
