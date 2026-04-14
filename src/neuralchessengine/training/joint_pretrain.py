import chess
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.joint import JointPretrainWeights, build_joint_pretrain_batch, joint_pretrain_loss
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.runtime.device import require_cuda
from neuralchessengine.training.train_step import build_optimizer

_JOINT_GAMES = [
    GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "g1f3", "b8c6"),
    ),
    GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"),
    ),
]


def joint_pretrain_step(
    model,
    optimizer,
    batch,
    device: torch.device,
    weights: JointPretrainWeights | None = None,
):
    model.train()
    first_param = next(model.parameters(), None)
    same_type = first_param is None or first_param.device.type == device.type
    same_index = first_param is None or device.index is None or first_param.device.index == device.index
    if not (same_type and same_index):
        raise ValueError(
            f"joint_pretrain_step expected model parameters on {device}, found {first_param.device}. "
            "Move the model to the target device before building the optimizer."
        )
    w = weights if weights is not None else JointPretrainWeights()
    device_batch = batch.to(device)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(device_batch.pretrain.board)
    loss, metrics = joint_pretrain_loss(outputs, device_batch, w)
    loss.backward()
    optimizer.step()
    return {name: float(value.cpu()) for name, value in metrics.items()}


def run_joint_pretrain_smoke(num_steps: int = 4, weights: JointPretrainWeights | None = None):
    device = require_cuda()
    config = ModelConfig()
    batch = build_joint_pretrain_batch(
        _JOINT_GAMES,
        history_len=config.history_len,
        mask_probability=0.35,
        seed=11,
    ).to(device)
    model = RepresentationPretrainer(config).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)

    metrics = {}
    for _ in range(num_steps):
        metrics = joint_pretrain_step(model, optimizer, batch, device=device, weights=weights)
    return metrics
