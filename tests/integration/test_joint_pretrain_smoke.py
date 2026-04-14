import pytest
import torch

from neuralchessengine.training.joint_pretrain import joint_pretrain_step, run_joint_pretrain_smoke
from neuralchessengine.training.train_step import build_optimizer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="joint smoke matches other pretrain CUDA paths")
def test_run_joint_pretrain_smoke_returns_aux_metrics() -> None:
    metrics = run_joint_pretrain_smoke(num_steps=2)
    assert "loss" in metrics
    assert "masked_square_loss" in metrics
    assert "repetition_loss" in metrics
    assert "next_move_loss" in metrics
    assert "drawability_loss" in metrics
    assert "next_in_check_loss" in metrics
    assert torch.isfinite(torch.tensor(metrics["loss"]))


def test_joint_pretrain_step_cpu_runs_and_reports_combined_metrics() -> None:
    from neuralchessengine.config import ModelConfig
    from neuralchessengine.pretrain.joint import JointPretrainWeights, build_joint_pretrain_batch
    from neuralchessengine.pretrain.model import RepresentationPretrainer

    import chess

    from neuralchessengine.board.history import GameHistory

    games = [
        GameHistory(
            start_fen=chess.STARTING_FEN,
            moves=("e2e4",),
        ),
    ]
    config = ModelConfig()
    batch = build_joint_pretrain_batch(games, history_len=config.history_len, seed=0)
    model = RepresentationPretrainer(config)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    weights = JointPretrainWeights(repetition=0.5, next_move=2.0)
    metrics = joint_pretrain_step(
        model,
        optimizer,
        batch,
        device=torch.device("cpu"),
        weights=weights,
    )
    assert "repetition_loss" in metrics
    assert "next_move_loss" in metrics
    assert torch.isfinite(torch.tensor(metrics["loss"]))
