import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifier import accepted, build_judge_prompt, first_critique, parse_judgments


def test_parse_yes():
    j = parse_judgments(["YES"])[0]
    assert j.accept is True


def test_parse_no_with_reason():
    j = parse_judgments(["NO: dropped a factor of 10"])[0]
    assert j.accept is False
    assert "dropped a factor" in j.reason


def test_parse_malformed_defaults_to_reject():
    j = parse_judgments(["uh I guess maybe"])[0]
    assert j.accept is False


def test_accepted_requires_threshold():
    votes = ["YES"] * 7 + ["NO: close but off by one"]
    judgments = parse_judgments(votes)
    assert accepted(judgments, required_agreement=8) is False
    assert accepted(judgments, required_agreement=7) is True


def test_first_critique_returns_first_rejection_reason():
    votes = ["YES", "NO: first reason", "NO: second reason"]
    judgments = parse_judgments(votes)
    assert first_critique(judgments) == "first reason"


def test_first_critique_empty_when_all_accept():
    judgments = parse_judgments(["YES", "YES"])
    assert first_critique(judgments) == ""


def test_judge_prompt_includes_statement_and_trace():
    prompt = build_judge_prompt("2+2=?", "Answer: 4")
    assert "2+2=?" in prompt
    assert "Answer: 4" in prompt
