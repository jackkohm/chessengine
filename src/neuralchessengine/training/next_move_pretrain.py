import chess
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.losses import next_move_cross_entropy_loss
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.pretrain.next_move import build_next_move_pretrain_batch
from neuralchessengine.runtime.device import require_cuda
from neuralchessengine.training.train_step import build_optimizer

_NEXT_MOVE_GAMES = [
    GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "g1f3", "b8c6"),
    ),
]


def next_move_pretrain_loss(outputs, batch):
    next_move = next_move_cross_entropy_loss(outputs, batch.next_move_targets)
    return next_move, {
        "loss": next_move.detach(),
        "next_move_loss": next_move.detach(),
    }


def next_move_pretrain_step(model, optimizer, batch, device: torch.device):
    model.train()
    first_param = next(model.parameters(), None)
    same_type = first_param is None or first_param.device.type == device.type
    same_index = first_param is None or device.index is None or first_param.device.index == device.index
    if not (same_type and same_index):
        raise ValueError(
            f"next_move_pretrain_step expected model parameters on {device}, found {first_param.device}. "
            "Move the model to the target device before building the optimizer."
        )
    device_batch = batch.to(device)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(device_batch.board)
    loss, metrics = next_move_pretrain_loss(outputs, device_batch)
    loss.backward()
    optimizer.step()
    return {name: float(value.cpu()) for name, value in metrics.items()}


def run_next_move_pretrain_smoke(num_steps: int = 4):
    device = require_cuda()
    config = ModelConfig()
    batch = build_next_move_pretrain_batch(_NEXT_MOVE_GAMES, history_len=config.history_len).to(device)
    model = RepresentationPretrainer(config).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)

    metrics = {}
    for _ in range(num_steps):
        metrics = next_move_pretrain_step(model, optimizer, batch, device=device)
    return metrics
