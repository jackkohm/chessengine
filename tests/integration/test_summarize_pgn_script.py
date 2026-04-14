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


def test_data_package_exports_corpus_helpers_without_torch(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-c",
        "\n".join(
            (
                "import json",
                "from pathlib import Path",
                "from neuralchessengine.data import load_game_corpus, summarize_game_corpus",
                "summary = summarize_game_corpus(load_game_corpus(Path('tests/fixtures/pgn/human_games.pgn')))",
                "print(json.dumps({'total_games': summary.total_games, 'total_plies': summary.total_plies}, sort_keys=True))",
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
    assert json.loads(completed.stdout) == {"total_games": 1, "total_plies": 6}


def test_summarize_pgn_script_runs_without_torch(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/summarize_pgn.py", "tests/fixtures/pgn/human_games.pgn"],
        cwd=ROOT,
        env=_torch_block_env(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "games_by_result": {"1-0": 1},
        "games_by_source": {"human": 1},
        "path": "tests/fixtures/pgn/human_games.pgn",
        "rejected_games": 0,
        "rejections_by_kind": {},
        "total_games": 1,
        "total_plies": 6,
    }
