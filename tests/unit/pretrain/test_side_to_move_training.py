import chess

import pytest
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.pretrain.side_to_move import build_side_to_move_pretrain_batch
from neuralchessengine.training.side_to_move_pretrain import side_to_move_pretrain_step
from neuralchessengine.training.train_step import build_optimizer

_SIDE_TO_MOVE_GAMES = [
    GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"),
    ),
]


def test_side_to_move_pretrain_step_returns_finite_loss_and_updates_model() -> None:
    batch = build_side_to_move_pretrain_batch(_SIDE_TO_MOVE_GAMES, history_len=8)
    model = RepresentationPretrainer(ModelConfig())
    optimizer = build_optimizer(model, learning_rate=1e-3)
    before = next(model.parameters()).detach().clone()

    metrics = side_to_move_pretrain_step(model, optimizer, batch, device=torch.device("cpu"))

    after = next(model.parameters()).detach()
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert not torch.equal(before, after)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this device contract check")
def test_side_to_move_pretrain_step_requires_model_to_be_on_target_device() -> None:
    batch = build_side_to_move_pretrain_batch(_SIDE_TO_MOVE_GAMES, history_len=8)
    model = RepresentationPretrainer(ModelConfig())
    optimizer = build_optimizer(model, learning_rate=1e-3)

    with pytest.raises(ValueError, match="side_to_move_pretrain_step expected model parameters on cuda"):
        side_to_move_pretrain_step(model, optimizer, batch, device=torch.device("cuda"))
