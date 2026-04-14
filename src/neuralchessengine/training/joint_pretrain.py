from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path

import chess
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.game_corpus import GameSource, load_game_corpus
from neuralchessengine.data.joint_corpus import (
    filter_corpus_records_by_source,
    game_histories_from_corpus,
    sample_histories_with_source_weights,
)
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


def run_joint_pretrain_corpus_smoke(
    pgn_path: str | Path,
    num_steps: int = 4,
    *,
    batch_size: int = 2,
    sources: set[GameSource] | None = None,
    source_weights: Mapping[GameSource, float] | None = None,
    seed: int = 11,
    weights: JointPretrainWeights | None = None,
) -> dict[str, float]:
    """Joint pretrain on real PGN-derived `GameHistory` records (CUDA), like `run_joint_pretrain_smoke`."""
    device = require_cuda()
    path = Path(pgn_path)
    loaded = load_game_corpus(path)
    records = filter_corpus_records_by_source(loaded.games, sources)
    if not records:
        raise ValueError("no games available after optional source filtering")

    config = ModelConfig()
    rng = random.Random(seed)
    model = RepresentationPretrainer(config).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    w = weights if weights is not None else JointPretrainWeights()

    metrics: dict[str, float] = {}
    for step in range(num_steps):
        if source_weights is not None:
            games = sample_histories_with_source_weights(
                records,
                source_weights,
                n=batch_size,
                rng=rng,
            )
        else:
            histories = game_histories_from_corpus(records)
            n = len(histories)
            games = [histories[(step * batch_size + j) % n] for j in range(batch_size)]

        batch = build_joint_pretrain_batch(
            games,
            history_len=config.history_len,
            mask_probability=0.35,
            seed=seed + step,
        ).to(device)
        metrics = joint_pretrain_step(model, optimizer, batch, device=device, weights=w)
    return metrics
