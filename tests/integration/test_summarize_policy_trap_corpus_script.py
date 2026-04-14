import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "policy_traps" / "sample.csv"


def _torch_block_env(tmp_path: Path) -> dict[str, str]:
    sitecustomize = tmp_path / "sitecustomize.py"
    sitecustomize.write_text(
        "\n".join(
            (
                "import builtins",
                "_real_import = builtins.__import__",
                "def _guard(name, globals=None, locals=None, fromlist=(), level=0):",
                "    if name == 'torch' or name.startswith('torch.'):",
                "        raise ImportError('torch import blocked by test')",
                "    return _real_import(name, globals, locals, fromlist, level)",
                "builtins.__import__ = _guard",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    pythonpath_entries = [str(tmp_path), str(ROOT / "src")]
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    return env


def test_policy_trap_corpus_imports_without_torch(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-c",
        "\n".join(
            (
                "import json",
                "from pathlib import Path",
                "from neuralchessengine.data.policy_trap_corpus import load_policy_trap_corpus, summarize_policy_trap_corpus",
                f"summary = summarize_policy_trap_corpus(load_policy_trap_corpus(Path(r'{FIXTURE}')))",
                "print(json.dumps({",
                "    'accepted_records': summary.accepted_records,",
                "    'rejected_records': summary.rejected_records,",
                "}, sort_keys=True))",
            )
        ),
    ]

    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=_torch_block_env(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "accepted_records": 2,
        "rejected_records": 5,
    }


def test_summarize_policy_trap_corpus_script_runs_without_torch(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/summarize_policy_trap_corpus.py", str(FIXTURE)],
        cwd=ROOT,
        env=_torch_block_env(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "accepted_records": 2,
        "path": str(FIXTURE),
        "rejected_records": 5,
        "rejections_by_kind": {
            "illegal_refutation_after_trap": 1,
            "illegal_safe_at_root": 1,
            "illegal_trap_at_root": 1,
            "malformed_fen": 1,
            "malformed_row": 1,
        },
        "source_frequencies": {"lichess": 1, "program": 1},
        "theme_frequencies": {
            "fork": 1,
            "opening-line": 1,
            "tactic": 1,
        },
    }
