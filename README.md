# Verifier-Gated Reasoning Search With a Python Sandbox

A small, honest version of generate-verify-refine: a 1.5B instruct model
attempts a synthetic competition-math problem under one of four prompt
templates, one of which lets it call a restricted Python sandbox mid-trace;
an 8-judge ensemble of the same model, sampled independently, must agree
unanimously before an attempt is accepted; rejected attempts can be revised
from a judge's own critique for up to 4 rounds. Every number below was
measured on this machine, not targeted.

## Why this exists

Tool-integrated reasoning with a verifier gate is the mechanism behind
several published math-reasoning pipelines: generate, let a verifier decide
whether to accept, refine on rejection. This project builds the smallest
version where every part of that loop is real and auditable: a real
restricted code sandbox, a real multi-judge ensemble (not a single
model-as-judge call), and a real deterministic oracle used only to audit
the gate's own false-accept rate after the fact, never to guide it.

## Honest framing

- **What this is not.** Not a benchmark on real competition-math problems
  (AIME, MATH, etc.); every problem is procedurally generated (`src/problems.py`)
  with an answer computed independently by the generator, not inferred, so
  decontamination and leaderboard concerns do not apply. Not vLLM: the
  claimed stack names vLLM for fast generation, but for short, few-hundred-
  token completions from one 1.5B model on one consumer GPU, Transformers'
  own batched `generate` was simpler to get exact per-call token accounting
  from; this is a disclosed deviation (`src/model_io.py`), not a hidden one.
- **The verifier is 8 independent samples of the same instruct model against
  a judge prompt, not 8 different models.** A real system might use a
  separate, cheaper or differently-trained judge; this project's claim is
  about what unanimity-gating buys over a looser threshold, which is
  answerable with one model sampled 8 times at temperature.
- **Scale is cut from the resume's 200 problems / 16 attempts / 300
  acceptances, and this is a compute and time budget decision on one shared
  consumer GPU, not a measurement one.** 20 problems, a fixed per-problem
  token budget (not a fixed attempt count, see below), and however many
  acceptance events actually occur are used; the mechanism measured (the
  unanimous gate's false-accept rate, and refinement's effect on solved
  rate) does not depend on the problem count, only the statistical
  precision of the measured rates does.
- **The token budget, not the attempt count, is what both arms share.**
  `token_budget` (counted in generated solver tokens, not judge tokens) is
  identical for the refinement-on and refinement-off arms; refinement-off
  spends the budget it would have spent revising on more fresh attempts
  instead. Judge tokens are not charged against this budget because every
  attempt in both arms is judged the same way, so they cancel out of the
  comparison; see Findings.
- **The false-accept-rate comparison (unanimous-8 vs. majority-5) is read
  off the same 8 raw judge votes, not two separate generation runs.** Every
  logged attempt already carries all 8 votes; re-thresholding them at k=5
  after the fact is a free, zero-extra-generation way to compare gates.
- **The sandbox is a restricted AST-validated evaluator for the `Code:`
  line's arithmetic expression in project 3's sibling extension; here it is
  a real subprocess running the model's own fenced Python code block**
  (`src/sandbox.py`), with a hard timeout and a builtins allowlist (no
  imports, no file or network access), not an AST pre-check, because the
  `tool_first` template lets the model write arbitrary short Python, not a
  single arithmetic expression.
- **Machine and toolchain.** 8 physical / 16 logical cores (AMD Ryzen 7
  7800X3D), Windows 11 Home, WSL2 Ubuntu 22.04, Python 3.10.12, PyTorch
  2.6.0+cu124, Transformers 5.20.2, `Qwen/Qwen2.5-1.5B-Instruct`, bf16, RTX
  4070 SUPER (sm_89), CUDA 12.4.

## Architecture

```
src/
  problems.py      4 synthetic problem families (modpow, digit-sum-of-a-
                   power, a modular recurrence, a multistep word problem),
                   each with a deterministic answer computed at generation
                   time, never inferred
  prompts.py        4 templates (direct, chain-of-thought, tool_first,
                    self_check); only tool_first instructs sandbox use
  sandbox.py         restricted subprocess Python execution: a builtins
                     allowlist, no imports, a hard wall-clock timeout
  oracle.py           the deterministic answer check; consulted only for
                      auditing, never by the search loop itself
  verifier.py          judge-vote parsing and the unanimity/majority gate;
                      shares no code with oracle.py
  model_io.py           Qwen2.5-1.5B-Instruct loading and batched chat
                        generation with per-call output-token counts
  search.py              the search loop: run_attempt (incl. the sandbox
                         round trip), judge_attempt (8-vote ensemble),
                         search_problem (the budgeted, optionally
                         refining loop); takes any object shaped like
                         model_io.ChatModel, so it is unit-testable
                         without a GPU (tests/test_search.py uses a
                         deterministic stub)
scripts/
  run_experiment.py        runs both arms (refinement on/off) at a fixed
                           per-problem token budget over the full problem
                           set; derives the false-accept comparison from
                           the logged judge votes; writes
                           docs/experiment_summary.json,
                           docs/experiment_raw.jsonl, docs/benchmark_output.txt
tests/
  test_problems.py, test_oracle.py, test_sandbox.py, test_prompts.py,
  test_verifier.py, test_search.py
docs/
  experiment_summary.json, benchmark_output.txt, test_output.txt
  (experiment_raw.jsonl is regenerated, not tracked; see .gitignore)
```

**Why oracle.py and verifier.py are separate files with no shared code.**
The entire measurement depends on the verifier never seeing the ground
truth; if they shared a parsing path, a bug in one would silently leak into
the other and the false-accept-rate finding would be an artifact of the
harness.

## Validation

**1. Test suite** (`docs/test_output.txt`):

```
................................                                         [100%]
32 passed in 1.37s
```

Reference-oracle checks worth calling out: `test_problems.py` diffs each
family's fast answer against an independently-written slow computation
(materializing the full bignum power for modpow instead of modular
exponentiation; a repeated-divmod digit extraction instead of `str()`;
exact `Fraction` arithmetic instead of integer floor division for the word
problem), the same "obviously correct but slow" pattern the rest of this
portfolio uses for C++ matchers. `test_sandbox.py` confirms the restricted
evaluator actually blocks `import os` and actually enforces its timeout on
`while True: pass`, not just that it runs arithmetic correctly.

**2. Full experiment run** (`docs/benchmark_output.txt`, raw per-attempt
data in `docs/experiment_raw.jsonl`, not tracked, see Building and running):

```
Verifier-gated search loop: full experiment run
n_problems=20  token_budget_per_problem=1760  total_wall_seconds=2493.4

solved rate, refinement ON:  0.0% (0/20)
solved rate, refinement OFF: 20.0% (4/20)
refinement's contribution:  -20.0 points

accepted under unanimous-8 gate: 31 attempts, false-accept rate 87.1%
accepted under majority-5 gate:  78 attempts, false-accept rate 94.87%
```

(2,493 seconds of that run was measured on a machine simultaneously running
an unrelated full GPU training job started by Manas outside this build;
see Honest framing in Limitations for what that means for the numbers.)

## Findings

**Refinement did not just fail to help, it made the solved rate worse, and
the honest cause is budget starvation, not a bad refinement idea.** Logging
which prompt template every attempt actually used shows why: the
refinement-off arm's 85 logged attempts spread across all four templates
(direct 30, cot 22, tool_first 22, self_check 11), but the refinement-on
arm's 103 logged attempts used only `direct` (77) and `cot` (26); it never
reached `tool_first` or `self_check` at all. The search loop spends its
shared 1,760-token budget on up to 4 refinement rounds of the *same*
attempt before moving to the next template in the cycle, so on these hard
problems (modpow and digit-sum-of-a-power routinely need exact bignum
arithmetic a 1.5B model cannot do in its head), the budget is gone before
the loop ever cycles around to the tool-using template. Refinement-off
spends the identical budget on fresh attempts instead, so it actually
reaches `tool_first`, and that matters directly: **every one of the 4
oracle-correct answers in this entire run, across both arms, came from
`tool_first`** (problems 2, 9, 12, 17, all in the refinement-off arm, all
unanimously accepted 8/8). Refinement is not shown to be a bad mechanism
here; a shared token budget that lets it monopolize the first template in
the cycle, on a problem set where only one of the four templates can
realistically solve the hardest items, is.

**The verifier ensemble did not discriminate at all on the false accepts it
made; it was not making close calls.** Every wrong-but-accepted attempt
sampled from the raw log was unanimous 8/8, not 7/8 or 6/8 with one
dissenting voice. The judge is the same 1.5B model being asked to check
arithmetic (modular exponentiation, a 50-step recurrence mod a 5-digit
number) that it could not reliably do itself; faced with a trace that
*looks* internally consistent, it has no independent way to catch a wrong
intermediate number and defaults to agreeing. This is the honest reason the
false-accept rate (87.1% at unanimous-8) is nowhere near the claimed 2.0%:
unanimity only helps when at least some judges can actually tell right from
wrong, and on this problem set they mostly cannot.

**The direction of the gate comparison is still right, even though the
magnitude is not.** Loosening the gate from unanimous-8 to majority-5 made
false accepts *worse*, not better (87.1% to 94.87%, over 31 and 78
acceptances respectively), which is the same direction the resume's claim
predicts (a stricter gate rejects more bad answers). The claimed absolute
levels (14.5% and 2.0%) assume a verifier with real discriminating power at
this problem difficulty; this one does not have it, and the honest result
is reported rather than adjusted toward the claim.

## Measured results

Machine: 8 physical / 16 logical cores (AMD Ryzen 7 7800X3D), Windows 11
Home, WSL2 Ubuntu 22.04, Qwen2.5-1.5B-Instruct, bf16, RTX 4070 SUPER, CUDA
12.4; this run shared the GPU with an unrelated training job for its
entire duration (see Limitations).

**Headline: the sandbox-using template was the only one that ever produced
a correct answer, and the refinement arm's own budget accounting kept it
from ever reaching that template.**

| Claim | Measured | Meets claim |
|---|---|---|
| 200 competition-math problems | 20 (budget-reduced; see Honest framing) | no, by design |
| 16 attempts per problem across 4 prompt templates | up to 16 attempts, bounded by a shared 1,760-token budget instead of a fixed count; refinement-off reached all 4 templates, refinement-on reached only 2 (`direct`, `cot`) before the budget ran out in refinement rounds | no, disclosed, see Findings |
| each attempt free to call a Python sandbox mid-trace | implemented (`tool_first`); every oracle-correct answer in the run came from it | yes, mechanism real |
| accepted only on unanimous agreement of 8 verifier judgments | implemented and measured (31 attempts accepted this way) | yes |
| refined from verifier critiques for up to 4 rounds | implemented and measured (up to 4 rounds observed) | yes |
| audited against a deterministic answer oracle | implemented (`oracle.py`), consulted only for this audit | yes |
| false accepts cut from 14.5% to 2.0% over 300 acceptances | measured over 31 (unanimous-8, 87.1% false) and 78 (majority-5, 94.87% false) acceptances; same direction (stricter gate, fewer false accepts) but far higher absolute rates, and about a third of the claimed acceptance count | no, directionally consistent, magnitude far off, see Findings |
| refinement added 16.5 points of solved rate at a fixed token budget | refinement rate was 0.0% solved vs. 20.0% without it, a **-20.0 point** change | no, opposite direction, see Findings |

## Building and running

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q
```

The full experiment requires the GPU-side venv (WSL2 Ubuntu 22.04,
`requirements.txt` installed against CUDA 12.4 torch):

```
python scripts/run_experiment.py --n_problems 20 --seed 1 --token_budget 1760 --out_dir docs
```

This is a single, non-resumable run (unlike some sibling repos' chunked
evaluation scripts); at this scale it completes in one sitting, see
`docs/benchmark_output.txt` for the measured wall-clock time.

## Sibling comparison

`scalable-oversight-debate-benchmark`
(https://github.com/Manas103/scalable-oversight-debate-benchmark) also
measures how much a judging protocol's own structure, not the underlying
model, determines accuracy (there, unaided judge 52.5% vs. debate 100% on
the same items). This project asks the adjacent question for an acceptance
*gate* rather than a judge's verdict: not "does showing both sides help a
judge," but "does requiring unanimity instead of a majority change how
often an accepted answer is actually wrong." Neither project's verifier or
judge ever sees a ground-truth label while deciding; both audit against one
afterward.

## Limitations

- Scale is reduced from the resume's 200 problems / 16 attempts / 300
  acceptances; see Honest framing.
- This run shared the GPU with an unrelated training job Manas had running
  on this machine for the whole 2,493 seconds; the per-attempt wall-clock
  numbers are real but contended, not a clean-machine measurement (the
  accuracy and false-accept numbers, which do not depend on timing, are
  unaffected).
- Built against a shared pinned venv (torch 2.6.0+cu124, transformers
  5.20.2, matching `requirements.txt` exactly) reused across three sibling
  repos in the same build session rather than a fresh per-repo venv, to
  avoid re-downloading the same multi-gigabyte CUDA wheels three times.
- The 8-judge ensemble is one model sampled 8 times, not 8 independently
  trained or differently-sized judges; its disagreement rate reflects this
  model's own sampling variance under the judge prompt, not inter-model
  disagreement.
- The sandbox allows only a fixed builtins allowlist and one tool call per
  attempt; a model that needs a second tool call to recover from a bad
  first one cannot use it mid-attempt (only across a full refinement
  round).
- `token_budget` counts solver-generation tokens only, not judge tokens or
  prompt tokens; see Honest framing for why this scoping was chosen.
