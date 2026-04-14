"""Self-play games → replay buffer → joint pretraining step (supervised objectives on recorded histories).

Callers may push :class:`~neuralchessengine.selfplay.types.SelfPlayOutcome` records into
:class:`~neuralchessengine.selfplay.buffer.RecentGamesBuffer` before calling
:func:`run_selfplay_joint_train_round` to train on externally supplied games; set
``new_games_per_round=0`` to optimize using replay only.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.joint import JointPretrainWeights, build_joint_pretrain_batch
from neuralchessengine.selfplay.arena import MoveSelector, SelfPlayConfig, play_selfplay_game
from neuralchessengine.selfplay.buffer import RecentGamesBuffer
from neuralchessengine.training.joint_pretrain import joint_pretrain_step


@dataclass(frozen=True)
class BoundedSelfPlayJointConfig:
    """One bounded round: optionally play new games, then train on a batch sampled from the buffer."""

    new_games_per_round: int = 0
    batch_size: int = 1
    mask_probability: float = 0.15
    sampling_seed: int = 0
    joint_batch_seed: int = 0
    self_play_config: SelfPlayConfig | None = None

    def __post_init__(self) -> None:
        if self.new_games_per_round < 0:
            raise ValueError("new_games_per_round must be non-negative")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")


def sample_game_histories_from_buffer(
    buffer: RecentGamesBuffer,
    batch_size: int,
    rng: random.Random,
) -> list[GameHistory]:
    """Draw ``batch_size`` histories with replacement from buffered self-play outcomes."""
    outcomes = buffer.as_tuple()
    if not outcomes:
        raise ValueError("cannot sample from empty RecentGamesBuffer")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    return [rng.choice(outcomes).history for _ in range(batch_size)]


def run_selfplay_joint_train_round(
    model,
    optimizer,
    buffer: RecentGamesBuffer,
    white: MoveSelector,
    black: MoveSelector,
    *,
    joint_weights: JointPretrainWeights | None,
    device: torch.device,
    model_config: ModelConfig,
    train_config: BoundedSelfPlayJointConfig,
) -> dict[str, float]:
    """Play up to ``new_games_per_round`` games into ``buffer``, then one joint pretrain step on sampled histories."""
    sp_cfg = train_config.self_play_config or SelfPlayConfig()
    for _ in range(train_config.new_games_per_round):
        buffer.push(play_selfplay_game(white, black, config=sp_cfg))

    rng = random.Random(train_config.sampling_seed)
    games = sample_game_histories_from_buffer(buffer, train_config.batch_size, rng)
    batch = build_joint_pretrain_batch(
        games,
        history_len=model_config.history_len,
        mask_probability=train_config.mask_probability,
        seed=train_config.joint_batch_seed,
    )
    return joint_pretrain_step(model, optimizer, batch, device=device, weights=joint_weights)
