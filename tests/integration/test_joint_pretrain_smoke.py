import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from neuralchessengine.training.joint_pretrain import joint_pretrain_step, run_joint_pretrain_smoke
from neuralchessengine.training.train_step import build_optimizer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="joint smoke matches other pretrain CUDA paths")
def test_run_joint_pretrain_smoke_returns_aux_metrics() -> None:
    metrics = run_joint_pretrain_smoke(num_steps=2)
    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["masked_square_loss"])
    assert math.isfinite(metrics["repetition_loss"])
    assert math.isfinite(metrics["next_move_loss"])
    assert math.isfinite(metrics["drawability_loss"])
    assert math.isfinite(metrics["next_in_check_loss"])
    assert math.isfinite(metrics["next_irreversible_loss"])
    assert math.isfinite(metrics["next_legal_count_bucket_loss"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="joint smoke matches other pretrain CUDA paths")
def test_joint_pretrain_smoke_script_reports_full_consequence_trio() -> None:
    repo_root = Path(__file__).resolve().parents[2]

    result = subprocess.run(
        [sys.executable, "scripts/run_joint_pretrain_smoke.py"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "next_in_check_loss" in result.stdout
    assert "next_irreversible_loss" in result.stdout
    assert "next_legal_count_bucket_loss" in result.stdout


def test_joint_pretrain_step_cpu_weights_full_consequence_trio_into_joint_loss() -> None:
    from neuralchessengine.config import ModelConfig
    from neuralchessengine.pretrain.joint import JointPretrainWeights, build_joint_pretrain_batch
    from neuralchessengine.pretrain.model import RepresentationPretrainer

    import chess

    from neuralchessengine.board.history import GameHistory

    games = [
        GameHistory(
            start_fen=chess.STARTING_FEN,
            moves=("e2e4", "e7e5", "d1h5"),
        ),
    ]
    config = ModelConfig()
    batch = build_joint_pretrain_batch(games, history_len=config.history_len, seed=0)
    model = RepresentationPretrainer(config)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    weights = JointPretrainWeights(
        masked_square=0.0,
        legal_move=0.0,
        attack_map=0.0,
        material_summary=0.0,
        king_safety=0.0,
        repetition=0.0,
        drawability=0.0,
        next_move=0.0,
        next_in_check=1.25,
        next_irreversible=2.5,
        next_legal_count_bucket=3.75,
    )
    metrics = joint_pretrain_step(
        model,
        optimizer,
        batch,
        device=torch.device("cpu"),
        weights=weights,
    )
    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["next_in_check_loss"])
    assert math.isfinite(metrics["next_irreversible_loss"])
    assert math.isfinite(metrics["next_legal_count_bucket_loss"])
    expected_loss = (
        weights.next_in_check * metrics["next_in_check_loss"]
        + weights.next_irreversible * metrics["next_irreversible_loss"]
        + weights.next_legal_count_bucket * metrics["next_legal_count_bucket_loss"]
    )
    assert math.isclose(metrics["loss"], expected_loss, rel_tol=1e-5)
