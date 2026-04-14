"""End-to-end self-training loop script smoke."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

from neuralchessengine.pretrain.checkpoint import load_representation_pretrainer_checkpoint
from neuralchessengine.runtime.planner_checkpoint import load_recurrent_planner_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def test_run_selftrain_loop_script_writes_latest_pretrainer_metrics_and_planner_checkpoint(
    tmp_path: Path,
) -> None:
    pretrainer_checkpoint = tmp_path / "pretrainer.pt"
    planner_checkpoint = tmp_path / "planner.pt"
    metrics_path = tmp_path / "rounds.jsonl"

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_selftrain_loop.py"),
            "--rounds",
            "2",
            "--games",
            "1",
            "--batch-size",
            "1",
            "--max-plies",
            "4",
            "--mask-probability",
            "0.0",
            "--selector-mode",
            "first-legal",
            "--device",
            "cpu",
            "--pretrainer-checkpoint",
            str(pretrainer_checkpoint),
            "--planner-checkpoint",
            str(planner_checkpoint),
            "--round-metrics",
            str(metrics_path),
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
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert pretrainer_checkpoint.is_file()
    assert planner_checkpoint.is_file()
    assert metrics_path.is_file()

    lines = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert len(lines) == 2
    assert [line["round_index"] for line in lines] == [1, 2]
    assert all(line["selector_mode"] == "first-legal" for line in lines)

    pretrainer = load_representation_pretrainer_checkpoint(pretrainer_checkpoint, device="cpu")
    planner = load_recurrent_planner_checkpoint(planner_checkpoint, device=torch.device("cpu"))

    assert pretrainer.next_move_head.weight.shape == planner.step.heads.policy_head.weight.shape
    assert planner.num_recurrent_steps == 2
