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


def test_run_selftrain_loop_script_resume_continues_round_numbers_and_replay_state(
    tmp_path: Path,
) -> None:
    pretrainer_checkpoint = tmp_path / "pretrainer.pt"
    planner_checkpoint = tmp_path / "planner.pt"
    metrics_path = tmp_path / "rounds.jsonl"

    first = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_selftrain_loop.py"),
            "--rounds",
            "1",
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

    assert first.returncode == 0, first.stderr

    second = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_selftrain_loop.py"),
            "--resume",
            "--rounds",
            "1",
            "--games",
            "0",
            "--replay-slots",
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
            "--learning-rate",
            "0.00025",
            "--pretrainer-checkpoint",
            str(pretrainer_checkpoint),
            "--planner-checkpoint",
            str(planner_checkpoint),
            "--round-metrics",
            str(metrics_path),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert second.returncode == 0, second.stderr
    assert pretrainer_checkpoint.is_file()
    assert planner_checkpoint.is_file()
    assert metrics_path.is_file()

    lines = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert len(lines) == 2
    assert [line["round_index"] for line in lines] == [1, 2]
    assert all(line["selector_mode"] == "first-legal" for line in lines)
    assert lines[1]["train_seeds"]["replay_sampling_seed"] == 1
    assert lines[1]["effective_model_config"]["d_model"] == 64
    assert lines[1]["effective_learning_rates"] == [0.00025]

    summary = json.loads(second.stdout)
    assert "rounds_completed" not in summary
    assert summary["rounds_completed_this_run"] == 1
    assert summary["total_rounds_completed"] == 2
    assert summary["last_round"]["round_index"] == 2
    assert summary["effective_model_config"]["num_recurrent_steps"] == 2
    assert summary["effective_learning_rates"] == [0.00025]

    pretrainer = load_representation_pretrainer_checkpoint(pretrainer_checkpoint, device="cpu")
    planner = load_recurrent_planner_checkpoint(planner_checkpoint, device=torch.device("cpu"))

    assert pretrainer.next_move_head.weight.shape == planner.step.heads.policy_head.weight.shape
    assert planner.num_recurrent_steps == 2
    assert getattr(pretrainer, "_checkpoint_training_state")["completed_rounds"] == 2
    assert getattr(pretrainer, "_checkpoint_training_state")["optimizer_state_dict"]["param_groups"][0]["lr"] == 0.00025


def test_run_selftrain_loop_script_resume_rejects_explicit_model_shape_mismatch(
    tmp_path: Path,
) -> None:
    pretrainer_checkpoint = tmp_path / "pretrainer.pt"
    planner_checkpoint = tmp_path / "planner.pt"
    metrics_path = tmp_path / "rounds.jsonl"

    first = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_selftrain_loop.py"),
            "--rounds",
            "1",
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
    assert first.returncode == 0, first.stderr

    resumed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_selftrain_loop.py"),
            "--resume",
            "--rounds",
            "1",
            "--games",
            "1",
            "--device",
            "cpu",
            "--pretrainer-checkpoint",
            str(pretrainer_checkpoint),
            "--planner-checkpoint",
            str(planner_checkpoint),
            "--round-metrics",
            str(metrics_path),
            "--d-model",
            "128",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert resumed.returncode != 0
    assert "does not match resume checkpoint" in resumed.stderr
