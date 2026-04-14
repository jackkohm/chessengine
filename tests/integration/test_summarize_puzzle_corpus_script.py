import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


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


def test_puzzle_corpus_module_imports_without_torch(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-c",
        "\n".join(
            (
                "import json",
                "from pathlib import Path",
                "from neuralchessengine.data.puzzle_corpus import load_puzzle_corpus, summarize_puzzle_corpus",
                "summary = summarize_puzzle_corpus(load_puzzle_corpus(Path('tests/fixtures/puzzles/lichess_sample.csv')))",
                "print(json.dumps({'accepted_puzzles': summary.accepted_puzzles, 'rejected_puzzles': summary.rejected_puzzles, 'total_solution_plies': summary.total_solution_plies}, sort_keys=True))",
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
        "accepted_puzzles": 2,
        "rejected_puzzles": 3,
        "total_solution_plies": 6,
    }


def test_summarize_puzzle_corpus_script_runs_without_torch(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/summarize_puzzle_corpus.py", "tests/fixtures/puzzles/lichess_sample.csv"],
        cwd=ROOT,
        env=_torch_block_env(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "accepted_puzzles": 2,
        "path": "tests/fixtures/puzzles/lichess_sample.csv",
        "puzzles_by_source": {"lichess": 2},
        "rejected_puzzles": 3,
        "rejections_by_kind": {
            "empty_solution_line": 1,
            "illegal_solution_sequence": 1,
            "malformed_fen": 1,
        },
        "theme_frequencies": {
            "fork": 2,
            "middlegame": 1,
            "short": 1,
        },
        "total_solution_plies": 6,
    }
