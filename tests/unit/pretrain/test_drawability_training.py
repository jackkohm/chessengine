import chess

import pytest
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.drawability import build_drawability_pretrain_batch
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.training.drawability_pretrain import drawability_pretrain_step
from neuralchessengine.training.train_step import build_optimizer

_DRAWABILITY_GAMES = [
    GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1", "f6g8") * 4,
    ),
]


def test_drawability_pretrain_step_returns_finite_loss_and_updates_model() -> None:
    batch = build_drawability_pretrain_batch(_DRAWABILITY_GAMES, history_len=8)
    model = RepresentationPretrainer(ModelConfig())
    optimizer = build_optimizer(model, learning_rate=1e-3)
    before = next(model.parameters()).detach().clone()

    metrics = drawability_pretrain_step(model, optimizer, batch, device=torch.device("cpu"))

    after = next(model.parameters()).detach()
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert not torch.equal(before, after)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this device contract check")
def test_drawability_pretrain_step_requires_model_to_be_on_target_device() -> None:
    batch = build_drawability_pretrain_batch(_DRAWABILITY_GAMES, history_len=8)
    model = RepresentationPretrainer(ModelConfig())
    optimizer = build_optimizer(model, learning_rate=1e-3)

    with pytest.raises(ValueError, match="drawability_pretrain_step expected model parameters on cuda"):
        drawability_pretrain_step(model, optimizer, batch, device=torch.device("cuda"))
