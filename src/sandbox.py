"""A restricted Python execution sandbox for mid-trace tool calls.

Runs in a separate process with a hard wall-clock timeout and a builtins
allowlist. No imports, no file or network access. This is a computation
sandbox for arithmetic, not a general-purpose code runner.
"""
from __future__ import annotations

import builtins
import io
import contextlib
import multiprocessing as mp
import re

_ALLOWED_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs", "min", "max", "sum", "range", "len", "int", "str", "float",
        "divmod", "sorted", "list", "dict", "set", "tuple", "pow", "print",
        "enumerate", "zip", "round", "bool",
    )
}

CODE_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)


def extract_code_block(text: str) -> str | None:
    match = CODE_BLOCK_RE.search(text)
    if not match:
        return None
    return match.group(1).strip()


def _run_in_subprocess(code: str, queue: "mp.Queue") -> None:
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, {"__builtins__": _ALLOWED_BUILTINS}, {})
        queue.put(("ok", buf.getvalue().strip()))
    except Exception as exc:  # noqa: BLE001 - sandbox must not crash the caller
        queue.put(("error", f"{type(exc).__name__}: {exc}"))


def run_sandboxed(code: str, timeout_s: float = 2.0) -> tuple[bool, str]:
    """Execute code in a restricted subprocess. Returns (ok, output_or_error)."""
    queue: mp.Queue = mp.Queue()
    proc = mp.Process(target=_run_in_subprocess, args=(code, queue))
    proc.start()
    proc.join(timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        return False, "TimeoutError: sandbox exceeded time limit"
    if queue.empty():
        return False, "Error: sandbox produced no output (likely killed)"
    status, payload = queue.get()
    return status == "ok", payload
