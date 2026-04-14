import chess
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.losses import repetition_cross_entropy_loss
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.pretrain.repetition import build_repetition_pretrain_batch
from neuralchessengine.runtime.device import require_cuda
from neuralchessengine.training.train_step import build_optimizer

_REPETITION_GAMES = [
    GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"),
    ),
]


def repetition_pretrain_loss(outputs, batch):
    repetition = repetition_cross_entropy_loss(outputs, batch.repetition_targets)
    return repetition, {
        "loss": repetition.detach(),
        "repetition_loss": repetition.detach(),
    }


def repetition_pretrain_step(model, optimizer, batch, device: torch.device):
    model.train()
    first_param = next(model.parameters(), None)
    same_type = first_param is None or first_param.device.type == device.type
    same_index = first_param is None or device.index is None or first_param.device.index == device.index
    if not (same_type and same_index):
        raise ValueError(
            f"repetition_pretrain_step expected model parameters on {device}, found {first_param.device}. "
            "Move the model to the target device before building the optimizer."
        )
    device_batch = batch.to(device)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(device_batch.board)
    loss, metrics = repetition_pretrain_loss(outputs, device_batch)
    loss.backward()
    optimizer.step()
    return {name: float(value.cpu()) for name, value in metrics.items()}


def run_repetition_pretrain_smoke(num_steps: int = 4):
    device = require_cuda()
    config = ModelConfig()
    batch = build_repetition_pretrain_batch(_REPETITION_GAMES, history_len=config.history_len).to(device)
    model = RepresentationPretrainer(config).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)

    metrics = {}
    for _ in range(num_steps):
        metrics = repetition_pretrain_step(model, optimizer, batch, device=device)
    return metrics
