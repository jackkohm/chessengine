import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "search_traces" / "sample_trace.jsonl"


def _torch_block_env(tmp_path: Path, *, include_src: bool) -> dict[str, str]:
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
    pythonpath_entries = [str(tmp_path)]
    if include_src:
        pythonpath_entries.append(str(ROOT / "src"))
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    return env


def test_search_trace_summary_module_imports_without_torch(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-c",
        "\n".join(
            (
                "import json",
                "from pathlib import Path",
                "from neuralchessengine.data.search_trace import load_search_trace_records",
                "from neuralchessengine.data.search_trace_summary import summarize_search_trace_records",
                f"summary = summarize_search_trace_records(load_search_trace_records(Path(r'{FIXTURE}')))",
                "print(json.dumps({",
                "    'total_records': summary.total_records,",
                "    'snapshot_count_frequencies': summary.snapshot_count_frequencies,",
                "    'budget_schedule_frequencies': {','.join(str(part) for part in schedule): count for schedule, count in summary.budget_schedule_frequencies.items()},",
                "    'average_branch_count': summary.average_branch_count,",
                "    'average_top_move_churn': summary.average_top_move_churn,",
                "    'label_coverage_counts': summary.label_coverage_counts,",
                "}, sort_keys=True))",
            )
        ),
    ]

    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=_torch_block_env(tmp_path, include_src=True),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "average_branch_count": 2.0,
        "average_top_move_churn": 0.5,
        "budget_schedule_frequencies": {"1,2,4": 2},
        "label_coverage_counts": {
            "collapse": 2,
            "conversion": 2,
            "mate_distance": 2,
            "move_quality": 2,
            "wdl": 2,
        },
        "snapshot_count_frequencies": {"3": 2},
        "total_records": 2,
    }


def test_summarize_search_trace_script_runs_without_torch_from_repo_root(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/summarize_search_trace.py", str(FIXTURE)],
        cwd=ROOT,
        env=_torch_block_env(tmp_path, include_src=False),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "average_branch_count": 2.0,
        "average_top_move_churn": 0.5,
        "budget_schedule_frequencies": {"1,2,4": 2},
        "label_coverage_counts": {
            "collapse": 2,
            "conversion": 2,
            "mate_distance": 2,
            "move_quality": 2,
            "wdl": 2,
        },
        "path": str(FIXTURE),
        "snapshot_count_frequencies": {"3": 2},
        "total_records": 2,
    }
