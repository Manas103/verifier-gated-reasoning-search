"""Runs the verifier-gated search loop over the full problem set under two
arms at a fixed per-problem token budget (refinement on vs off), then
derives the false-accept-rate comparison (unanimous-8 vs majority-5) from
the same logged judge votes. Writes docs/experiment_summary.json,
docs/experiment_raw.jsonl and docs/benchmark_output.txt.

Run from the repo root with the shared WSL venv:
  python scripts/run_experiment.py --n_problems 24 --seed 1 --out_dir docs
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_io import ChatModel
from problems import generate_problems
from search import SearchConfig, search_problem


def flatten_logs(result: dict, problem_id: int, arm: str) -> list[dict]:
    out = []
    for log in result["logs"]:
        out.append(
            {
                "problem_id": problem_id,
                "arm": arm,
                "template": log.template,
                "refine_round": log.refine_round,
                "oracle_correct": log.oracle_correct,
                "votes": [j.accept for j in log.judgments],
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_problems", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--token_budget", type=int, default=2200)
    ap.add_argument("--out_dir", type=str, default="docs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Qwen2.5-1.5B-Instruct...", flush=True)
    t_load = time.monotonic()
    model = ChatModel()
    print(f"Model loaded in {time.monotonic() - t_load:.1f}s", flush=True)

    problems = generate_problems(args.n_problems, seed=args.seed)
    print(f"Generated {len(problems)} problems", flush=True)

    cfg_refine = SearchConfig(token_budget=args.token_budget, refine_enabled=True)
    cfg_norefine = SearchConfig(token_budget=args.token_budget, refine_enabled=False)

    raw_rows: list[dict] = []
    per_problem: list[dict] = []
    t_start = time.monotonic()

    for p in problems:
        t0 = time.monotonic()
        result_a = search_problem(model, p, cfg_refine)
        t1 = time.monotonic()
        result_c = search_problem(model, p, cfg_norefine)
        t2 = time.monotonic()

        raw_rows.extend(flatten_logs(result_a, p.id, "refine_on"))
        raw_rows.extend(flatten_logs(result_c, p.id, "refine_off"))

        per_problem.append(
            {
                "problem_id": p.id,
                "family": p.family,
                "refine_on": {k: result_a[k] for k in ("accepted", "solved", "attempts_tried", "tokens_used")},
                "refine_off": {k: result_c[k] for k in ("accepted", "solved", "attempts_tried", "tokens_used")},
                "seconds_refine_on": round(t1 - t0, 2),
                "seconds_refine_off": round(t2 - t1, 2),
            }
        )
        print(
            f"[{p.id:>3}/{len(problems)}] {p.family:<16} "
            f"refine_on solved={result_a['solved']!s:<5} ({t1 - t0:5.1f}s)  "
            f"refine_off solved={result_c['solved']!s:<5} ({t2 - t1:5.1f}s)",
            flush=True,
        )

    total_seconds = time.monotonic() - t_start

    n = len(problems)
    solved_on = sum(1 for row in per_problem if row["refine_on"]["solved"])
    solved_off = sum(1 for row in per_problem if row["refine_off"]["solved"])

    accepted_k8 = [r for r in raw_rows if judge_accepted_from_votes(r["votes"], 8)]
    accepted_k5 = [r for r in raw_rows if judge_accepted_from_votes(r["votes"], 5)]
    false_rate_k8 = _false_rate(accepted_k8)
    false_rate_k5 = _false_rate(accepted_k5)

    summary = {
        "n_problems": n,
        "token_budget_per_problem": args.token_budget,
        "solved_rate_refine_on_pct": round(100 * solved_on / n, 2),
        "solved_rate_refine_off_pct": round(100 * solved_off / n, 2),
        "solved_rate_gain_points": round(100 * solved_on / n - 100 * solved_off / n, 2),
        "n_logged_attempts": len(raw_rows),
        "n_accepted_k8_unanimous": len(accepted_k8),
        "false_accept_rate_k8_unanimous_pct": false_rate_k8,
        "n_accepted_k5_majority": len(accepted_k5),
        "false_accept_rate_k5_majority_pct": false_rate_k5,
        "total_wall_seconds": round(total_seconds, 1),
    }

    (out_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "experiment_raw.jsonl").open("w") as f:
        for row in raw_rows:
            f.write(json.dumps(row) + "\n")

    report_lines = [
        "Verifier-gated search loop: full experiment run",
        f"n_problems={n}  token_budget_per_problem={args.token_budget}  total_wall_seconds={total_seconds:.1f}",
        "",
        f"solved rate, refinement ON:  {summary['solved_rate_refine_on_pct']}% ({solved_on}/{n})",
        f"solved rate, refinement OFF: {summary['solved_rate_refine_off_pct']}% ({solved_off}/{n})",
        f"refinement's contribution:  {summary['solved_rate_gain_points']} points",
        "",
        f"accepted under unanimous-8 gate: {len(accepted_k8)} attempts, false-accept rate {false_rate_k8}%",
        f"accepted under majority-5 gate:  {len(accepted_k5)} attempts, false-accept rate {false_rate_k5}%",
    ]
    (out_dir / "benchmark_output.txt").write_text("\n".join(report_lines) + "\n")
    print("\n".join(report_lines))


def judge_accepted_from_votes(votes: list[bool], k: int) -> bool:
    return sum(1 for v in votes if v) >= k


def _false_rate(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    wrong = sum(1 for r in rows if not r["oracle_correct"])
    return round(100 * wrong / len(rows), 2)


if __name__ == "__main__":
    main()
