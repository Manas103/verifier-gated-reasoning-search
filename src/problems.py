"""Procedural generator for synthetic competition-math-style problems.

Every problem carries a deterministic integer answer computed independently
of any model, used only as an audit oracle (src/oracle.py), never shown to
the search loop. Four families, chosen so a small instruct model gets some
right from reasoning alone and benefits from a Python sandbox call for the
ones that need exact bignum arithmetic.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Problem:
    id: int
    family: str
    statement: str
    answer: int


FAMILIES = ("modpow", "digit_sum_power", "recurrence", "word_multistep")


def _modpow_problem(rng: random.Random, pid: int) -> Problem:
    base = rng.randint(7, 97)
    exp = rng.randint(40, 400)
    mod = rng.randint(1000, 999_983)
    answer = pow(base, exp, mod)
    statement = (
        f"Compute {base}^{exp} mod {mod}. Give the result as a single "
        f"non-negative integer less than {mod}."
    )
    return Problem(pid, "modpow", statement, answer)


def _digit_sum_power_problem(rng: random.Random, pid: int) -> Problem:
    base = rng.randint(2, 29)
    exp = rng.randint(18, 48)
    value = base**exp
    answer = sum(int(d) for d in str(value))
    statement = f"Let N = {base}^{exp}. Compute the sum of the decimal digits of N."
    return Problem(pid, "digit_sum_power", statement, answer)


def _recurrence_problem(rng: random.Random, pid: int) -> Problem:
    a0 = rng.randint(1, 20)
    k = rng.randint(2, 9)
    c = rng.randint(1, 15)
    n = rng.randint(25, 70)
    mod = rng.randint(1000, 99_991)
    a = a0
    for _ in range(n):
        a = (a * k + c) % mod
    statement = (
        f"A sequence satisfies a_0 = {a0} and a_n = (a_{{n-1}} * {k} + {c}) mod {mod} "
        f"for n >= 1. Compute a_{n}."
    )
    return Problem(pid, "recurrence", statement, a)


def _word_multistep_problem(rng: random.Random, pid: int) -> Problem:
    crates = rng.randint(8, 40)
    per_crate = rng.randint(12, 60)
    price_cents = rng.randint(150, 950)
    discount_pct = rng.choice((0, 5, 10, 15, 20))
    shipping_cents = rng.randint(0, 4000)
    units = crates * per_crate
    gross_cents = units * price_cents
    discounted_cents = gross_cents - (gross_cents * discount_pct) // 100
    total_cents = discounted_cents + shipping_cents
    statement = (
        f"A warehouse ships {crates} crates of {per_crate} units each. Each unit "
        f"costs {price_cents} cents. The order gets a {discount_pct}% discount off "
        f"the unit total, then a flat {shipping_cents}-cent shipping charge is added. "
        f"Compute the final total in cents, as an integer."
    )
    return Problem(pid, "word_multistep", statement, total_cents)


_BUILDERS = {
    "modpow": _modpow_problem,
    "digit_sum_power": _digit_sum_power_problem,
    "recurrence": _recurrence_problem,
    "word_multistep": _word_multistep_problem,
}


def generate_problems(n: int, seed: int) -> list[Problem]:
    """Generate n problems, cycling evenly through the four families."""
    rng = random.Random(seed)
    problems = []
    for i in range(n):
        family = FAMILIES[i % len(FAMILIES)]
        problems.append(_BUILDERS[family](rng, i))
    return problems
