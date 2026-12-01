import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from problems import FAMILIES, generate_problems


def test_generates_requested_count_cycling_families():
    problems = generate_problems(20, seed=7)
    assert len(problems) == 20
    assert {p.family for p in problems} == set(FAMILIES)
    assert [p.family for p in problems[:4]] == list(FAMILIES)


def test_deterministic_for_fixed_seed():
    a = generate_problems(12, seed=42)
    b = generate_problems(12, seed=42)
    assert [p.answer for p in a] == [p.answer for p in b]
    assert [p.statement for p in a] == [p.statement for p in b]


def test_modpow_answer_matches_slow_bignum_reference():
    """pow(base, exp, mod) uses fast modular exponentiation; the slow,
    obviously-correct reference materializes the full power first."""
    problems = [p for p in generate_problems(40, seed=3) if p.family == "modpow"]
    assert problems
    for p in problems:
        import re

        base, exp, mod = map(int, re.findall(r"\d+", p.statement)[:3])
        slow_reference = (base**exp) % mod
        assert p.answer == slow_reference


def test_digit_sum_power_matches_independent_digit_extraction():
    """str()-based digit extraction (the generator's method) diffed against
    an independent repeated divmod-by-10 extraction."""
    problems = [p for p in generate_problems(40, seed=9) if p.family == "digit_sum_power"]
    assert problems
    for p in problems:
        import re

        base, exp = map(int, re.findall(r"\d+", p.statement)[:2])
        value = base**exp
        total = 0
        while value > 0:
            value, digit = divmod(value, 10)
            total += digit
        assert p.answer == total


def test_recurrence_matches_independently_written_loop():
    import re

    problems = [p for p in generate_problems(40, seed=11) if p.family == "recurrence"]
    assert problems
    for p in problems:
        a0 = int(re.search(r"a_0 = (\d+)", p.statement).group(1))
        k = int(re.search(r"\* (\d+) \+", p.statement).group(1))
        c = int(re.search(r"\+ (\d+)\)", p.statement).group(1))
        mod = int(re.search(r"mod (\d+)", p.statement).group(1))
        n = int(re.search(r"Compute a_(\d+)", p.statement).group(1))
        a = a0
        step = 0
        while step < n:
            a = (a * k + c) % mod
            step += 1
        assert p.answer == a


def test_word_multistep_matches_exact_fraction_arithmetic():
    """Integer floor-division discount (the generator's method) diffed
    against exact rational arithmetic, floored the same way, on an
    independent code path."""
    import math
    import re

    problems = [p for p in generate_problems(40, seed=5) if p.family == "word_multistep"]
    assert problems
    for p in problems:
        nums = list(map(int, re.findall(r"\d+", p.statement)))
        crates, per_crate, price_cents, discount_pct, shipping_cents = nums
        units = crates * per_crate
        gross = units * price_cents
        discount_amount = math.floor(Fraction(gross * discount_pct, 100))
        total = (gross - discount_amount) + shipping_cents
        assert p.answer == total
