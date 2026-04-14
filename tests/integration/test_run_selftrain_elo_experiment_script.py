"""Subprocess integration coverage for ``run_selftrain_elo_experiment``."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_run_selftrain_elo_experiment_script_creates_rating_artifacts(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_selftrain_elo_experiment.py"),
            "--run-dir",
            str(run_dir),
            "--rounds",
            "1",
            "--eval-every",
            "1",
            "--games",
            "1",
            "--batch-size",
            "1",
            "--max-plies",
            "2",
            "--max-eval-plies",
            "4",
            "--games-per-opening",
            "1",
            "--opening-suite",
            "startpos-only",
            "--steps",
            "2",
            "--device",
            "cpu",
            "--d-model",
            "64",
            "--num-heads",
            "4",
            "--ffn-dim",
            "128",
            "--num-layers",
            "2",
            "--num-recurrent-steps",
            "2",
            "--dropout",
            "0.0",
        ],
        text=True,
        capture_output=True,
        cwd=str(ROOT),
        check=False,
    )

    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["total_rounds_completed"] == 1
    assert (run_dir / "planner-round-0000.pt").is_file()
    assert (run_dir / "planner-round-0001.pt").is_file()
    assert (run_dir / "elo" / "match_results.jsonl").is_file()
    assert (run_dir / "elo" / "ratings.csv").is_file()
    assert (run_dir / "elo" / "elo_curve.png").is_file()
