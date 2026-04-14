import chess
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.drawability import build_drawability_pretrain_batch
from neuralchessengine.pretrain.losses import drawability_cross_entropy_loss
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.runtime.device import require_cuda
from neuralchessengine.training.train_step import build_optimizer

_DRAWABILITY_GAMES = [
    GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1", "f6g8") * 4,
    ),
]


def drawability_pretrain_loss(outputs, batch):
    drawability = drawability_cross_entropy_loss(outputs, batch.drawability_targets)
    return drawability, {
        "loss": drawability.detach(),
        "drawability_loss": drawability.detach(),
    }


def drawability_pretrain_step(model, optimizer, batch, device: torch.device):
    model.train()
    first_param = next(model.parameters(), None)
    same_type = first_param is None or first_param.device.type == device.type
    same_index = first_param is None or device.index is None or first_param.device.index == device.index
    if not (same_type and same_index):
        raise ValueError(
            f"drawability_pretrain_step expected model parameters on {device}, found {first_param.device}. "
            "Move the model to the target device before building the optimizer."
        )
    device_batch = batch.to(device)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(device_batch.board)
    loss, metrics = drawability_pretrain_loss(outputs, device_batch)
    loss.backward()
    optimizer.step()
    return {name: float(value.cpu()) for name, value in metrics.items()}


def run_drawability_pretrain_smoke(num_steps: int = 4):
    device = require_cuda()
    config = ModelConfig()
    batch = build_drawability_pretrain_batch(_DRAWABILITY_GAMES, history_len=config.history_len).to(device)
    model = RepresentationPretrainer(config).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)

    metrics = {}
    for _ in range(num_steps):
        metrics = drawability_pretrain_step(model, optimizer, batch, device=device)
    return metrics
