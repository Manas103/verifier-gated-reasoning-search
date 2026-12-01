import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sandbox import extract_code_block, run_sandboxed


def test_extract_code_block_present():
    text = "preamble\n```python\nprint(1+1)\n```\npostamble"
    assert extract_code_block(text) == "print(1+1)"


def test_extract_code_block_absent():
    assert extract_code_block("no code here") is None


def test_sandbox_runs_arithmetic_and_captures_stdout():
    ok, out = run_sandboxed("print(pow(97, 240, 100003))")
    assert ok is True
    assert out == str(pow(97, 240, 100003))


def test_sandbox_blocks_import():
    ok, out = run_sandboxed("import os\nprint(os.listdir('.'))")
    assert ok is False
    assert "import" in out.lower() or "not defined" in out.lower()


def test_sandbox_enforces_timeout():
    start = time.monotonic()
    ok, out = run_sandboxed("while True:\n    pass", timeout_s=1.0)
    elapsed = time.monotonic() - start
    assert ok is False
    assert "timeout" in out.lower()
    assert elapsed < 5.0
