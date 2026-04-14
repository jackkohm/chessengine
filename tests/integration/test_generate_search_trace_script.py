import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_generate_search_trace_script_help_exits_zero() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/generate_search_trace.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "UCI" in completed.stdout or "budget" in completed.stdout.lower()
