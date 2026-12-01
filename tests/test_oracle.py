import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oracle import is_correct, parse_final_answer
from problems import Problem


def test_parses_last_answer_line():
    text = "scratch work\nAnswer: 5\nmore talk\nAnswer: 42"
    assert parse_final_answer(text) == 42


def test_parses_negative_answer_case_insensitively():
    assert parse_final_answer("answer:   -17") == -17


def test_no_answer_returns_none():
    assert parse_final_answer("I don't know") is None


def test_is_correct_true_and_false():
    p = Problem(id=1, family="word_multistep", statement="x", answer=99)
    assert is_correct(p, "work\nAnswer: 99") is True
    assert is_correct(p, "work\nAnswer: 100") is False
    assert is_correct(p, "no final line") is False
