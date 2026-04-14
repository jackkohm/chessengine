import chess
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.losses import (
    next_in_check_cross_entropy_loss,
    next_irreversible_cross_entropy_loss,
    next_legal_count_bucket_cross_entropy_loss,
)
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.pretrain.side_to_move import build_side_to_move_pretrain_batch
from neuralchessengine.runtime.device import require_cuda
from neuralchessengine.training.train_step import build_optimizer

_SIDE_TO_MOVE_GAMES = [
    GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"),
    ),
]


def side_to_move_pretrain_loss(outputs, batch):
    next_in_check = next_in_check_cross_entropy_loss(outputs, batch.next_in_check_targets)
    next_irreversible = next_irreversible_cross_entropy_loss(outputs, batch.next_irreversible_targets)
    next_legal_count_bucket = next_legal_count_bucket_cross_entropy_loss(
        outputs,
        batch.next_legal_count_bucket_targets,
    )
    loss = next_in_check + next_irreversible + next_legal_count_bucket
    return loss, {
        "loss": loss.detach(),
        "next_in_check_loss": next_in_check.detach(),
        "next_irreversible_loss": next_irreversible.detach(),
        "next_legal_count_bucket_loss": next_legal_count_bucket.detach(),
    }


def side_to_move_pretrain_step(model, optimizer, batch, device: torch.device):
    model.train()
    first_param = next(model.parameters(), None)
    same_type = first_param is None or first_param.device.type == device.type
    same_index = first_param is None or device.index is None or first_param.device.index == device.index
    if not (same_type and same_index):
        raise ValueError(
            f"side_to_move_pretrain_step expected model parameters on {device}, found {first_param.device}. "
            "Move the model to the target device before building the optimizer."
        )
    device_batch = batch.to(device)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(device_batch.board)
    loss, metrics = side_to_move_pretrain_loss(outputs, device_batch)
    loss.backward()
    optimizer.step()
    return {name: float(value.cpu()) for name, value in metrics.items()}


def run_side_to_move_pretrain_smoke(num_steps: int = 4):
    device = require_cuda()
    config = ModelConfig()
    batch = build_side_to_move_pretrain_batch(_SIDE_TO_MOVE_GAMES, history_len=config.history_len).to(device)
    model = RepresentationPretrainer(config).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)

    metrics = {}
    for _ in range(num_steps):
        metrics = side_to_move_pretrain_step(model, optimizer, batch, device=device)
    return metrics
