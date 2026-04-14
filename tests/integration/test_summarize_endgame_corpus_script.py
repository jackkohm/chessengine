import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "endgames" / "tablebase_sample.csv"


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


def test_endgame_corpus_module_imports_without_torch(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-c",
        "\n".join(
            (
                "import json",
                "from pathlib import Path",
                "from neuralchessengine.data.endgame_corpus import load_endgame_corpus, summarize_endgame_corpus",
                f"summary = summarize_endgame_corpus(load_endgame_corpus(Path(r'{FIXTURE}')))",
                "print(json.dumps({"
                "'accepted_positions': summary.accepted_positions, "
                "'rejected_positions': summary.rejected_positions, "
                "'result_frequencies': {result.value: count for result, count in summary.result_frequencies.items()}}, "
                "sort_keys=True))",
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
        "accepted_positions": 3,
        "rejected_positions": 5,
        "result_frequencies": {
            "draw": 1,
            "loss": 1,
            "win": 1,
        },
    }


def test_summarize_endgame_corpus_script_runs_without_torch(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/summarize_endgame_corpus.py", str(FIXTURE)],
        cwd=ROOT,
        env=_torch_block_env(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "accepted_positions": 3,
        "path": str(FIXTURE),
        "piece_count_frequencies": {
            "3": 1,
            "4": 1,
            "5": 1,
        },
        "rejected_positions": 5,
        "rejections_by_kind": {
            "invalid_dtm": 1,
            "invalid_dtz": 1,
            "invalid_wdl": 1,
            "malformed_fen": 1,
            "too_many_pieces": 1,
        },
        "result_frequencies": {
            "draw": 1,
            "loss": 1,
            "win": 1,
        },
    }
