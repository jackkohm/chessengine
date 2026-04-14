"""Self-play games → replay buffer → joint pretraining step (supervised objectives on recorded histories).

Callers may push :class:`~neuralchessengine.selfplay.types.SelfPlayOutcome` records into
:class:`~neuralchessengine.selfplay.buffer.RecentGamesBuffer` before calling
:func:`run_selfplay_joint_train_round` to train on externally supplied games; set
``new_games_per_round=0`` to optimize using replay only.

When :class:`SelfPlayJointMixSpec` is set on :class:`BoundedSelfPlayJointConfig`, one round
can mix fresh self-play, replay draws from the buffer, and optional PGN corpus histories
in a single bounded batch (see :func:`compose_mixed_selfplay_joint_batch`).
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.game_corpus import GameCorpusRecord
from neuralchessengine.data.joint_corpus import sample_histories_with_source_weights
from neuralchessengine.pretrain.joint import JointPretrainBatch, JointPretrainWeights, build_joint_pretrain_batch
from neuralchessengine.selfplay.arena import MoveSelector, SelfPlayConfig, play_selfplay_game
from neuralchessengine.selfplay.buffer import RecentGamesBuffer
from neuralchessengine.training.joint_pretrain import joint_pretrain_step

SlotSource = Literal["fresh", "replay", "corpus"]


@dataclass(frozen=True)
class SelfPlayJointMixSpec:
    """Slot counts for one joint batch: fresh games played this call, replay, corpus.

    Must satisfy ``fresh_slots + replay_slots + corpus_slots ==`` the parent
    :attr:`BoundedSelfPlayJointConfig.batch_size`.
    """

    fresh_slots: int
    replay_slots: int
    corpus_slots: int

    def __post_init__(self) -> None:
        if self.fresh_slots < 0 or self.replay_slots < 0 or self.corpus_slots < 0:
            raise ValueError("mix slot counts must be non-negative")

    def total(self) -> int:
        return self.fresh_slots + self.replay_slots + self.corpus_slots


@dataclass(frozen=True)
class MixedSelfPlayBatchMeta:
    """Inspectable record of how a mixed joint batch was assembled."""

    slot_sources: tuple[SlotSource, ...]
    counts: dict[str, int]
    joint_batch_seed: int
    replay_sampling_seed: int
    corpus_sampling_seed: int


@dataclass(frozen=True)
class SelfPlayJointTrainRoundResult:
    """Metrics from :func:`joint_pretrain_step` plus optional mix metadata."""

    metrics: dict[str, float]
    mix_meta: MixedSelfPlayBatchMeta | None = None


@dataclass(frozen=True)
class BoundedSelfPlayJointConfig:
    """One bounded round: optionally play new games, then train on a batch sampled from the buffer."""

    new_games_per_round: int = 0
    batch_size: int = 1
    mask_probability: float = 0.15
    sampling_seed: int = 0
    joint_batch_seed: int = 0
    self_play_config: SelfPlayConfig | None = None
    mix: SelfPlayJointMixSpec | None = None
    corpus_records: tuple[GameCorpusRecord, ...] | None = None
    replay_sampling_seed: int | None = None
    corpus_sampling_seed: int | None = None

    def __post_init__(self) -> None:
        if self.new_games_per_round < 0:
            raise ValueError("new_games_per_round must be non-negative")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not 0.0 <= self.mask_probability <= 1.0:
            raise ValueError("mask_probability must be in [0, 1]")
        if self.mix is not None:
            if self.mix.total() != self.batch_size:
                raise ValueError(
                    "mix slot counts must sum to batch_size: "
                    f"{self.mix.fresh_slots}+{self.mix.replay_slots}+{self.mix.corpus_slots}"
                    f" != {self.batch_size}"
                )
            if self.mix.fresh_slots != self.new_games_per_round:
                raise ValueError("mix.fresh_slots must equal new_games_per_round")
            if self.mix.corpus_slots > 0 and not self.corpus_records:
                raise ValueError("corpus_records is required when mix.corpus_slots > 0")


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


def compose_mixed_selfplay_joint_batch(
    *,
    buffer: RecentGamesBuffer,
    white: MoveSelector,
    black: MoveSelector,
    corpus_records: Sequence[GameCorpusRecord] | None,
    mix: SelfPlayJointMixSpec,
    self_play_config: SelfPlayConfig,
    model_config: ModelConfig,
    mask_probability: float,
    joint_batch_seed: int,
    replay_sampling_seed: int,
    corpus_sampling_seed: int,
) -> tuple[JointPretrainBatch, MixedSelfPlayBatchMeta]:
    """Build one joint pretraining batch from fresh self-play, buffer replay, and optional corpus games.

    Plays ``mix.fresh_slots`` games (appending each to ``buffer``), then samples
    ``mix.replay_slots`` histories from the buffer and ``mix.corpus_slots`` from
    ``corpus_records``. Histories are concatenated in fixed order:
    fresh → replay → corpus (deterministic, seed-controlled sampling within each segment).
    """
    sp_cfg = self_play_config
    fresh_histories: list[GameHistory] = []
    for _ in range(mix.fresh_slots):
        outcome = play_selfplay_game(white, black, config=sp_cfg)
        buffer.push(outcome)
        fresh_histories.append(outcome.history)

    replay_rng = random.Random(replay_sampling_seed)
    replay_histories = (
        sample_game_histories_from_buffer(buffer, mix.replay_slots, replay_rng)
        if mix.replay_slots > 0
        else []
    )

    corpus_rng = random.Random(corpus_sampling_seed)
    corpus_histories = (
        sample_histories_with_source_weights(corpus_records or (), {}, mix.corpus_slots, corpus_rng)
        if mix.corpus_slots > 0
        else []
    )

    slot_sources: list[SlotSource] = (
        ["fresh"] * len(fresh_histories)
        + ["replay"] * len(replay_histories)
        + ["corpus"] * len(corpus_histories)
    )
    games = fresh_histories + replay_histories + corpus_histories
    if len(games) != mix.total():
        raise RuntimeError("internal mix assembly mismatch")

    counts = dict(Counter(slot_sources))
    for key in ("fresh", "replay", "corpus"):
        counts.setdefault(key, 0)

    batch = build_joint_pretrain_batch(
        games,
        history_len=model_config.history_len,
        mask_probability=mask_probability,
        seed=joint_batch_seed,
    )
    meta = MixedSelfPlayBatchMeta(
        slot_sources=tuple(slot_sources),
        counts=counts,
        joint_batch_seed=joint_batch_seed,
        replay_sampling_seed=replay_sampling_seed,
        corpus_sampling_seed=corpus_sampling_seed,
    )
    return batch, meta


def run_selfplay_joint_train_round_detailed(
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
) -> SelfPlayJointTrainRoundResult:
    """Play new games into ``buffer``, then return metrics plus optional mixed-batch metadata."""
    sp_cfg = train_config.self_play_config or SelfPlayConfig()

    if train_config.mix is not None:
        replay_seed = (
            train_config.replay_sampling_seed
            if train_config.replay_sampling_seed is not None
            else train_config.sampling_seed
        )
        corpus_seed = (
            train_config.corpus_sampling_seed
            if train_config.corpus_sampling_seed is not None
            else train_config.sampling_seed + 1
        )
        batch, mix_meta = compose_mixed_selfplay_joint_batch(
            buffer=buffer,
            white=white,
            black=black,
            corpus_records=train_config.corpus_records,
            mix=train_config.mix,
            self_play_config=sp_cfg,
            model_config=model_config,
            mask_probability=train_config.mask_probability,
            joint_batch_seed=train_config.joint_batch_seed,
            replay_sampling_seed=replay_seed,
            corpus_sampling_seed=corpus_seed,
        )
        metrics = joint_pretrain_step(model, optimizer, batch, device=device, weights=joint_weights)
        return SelfPlayJointTrainRoundResult(metrics=metrics, mix_meta=mix_meta)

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
    metrics = joint_pretrain_step(model, optimizer, batch, device=device, weights=joint_weights)
    return SelfPlayJointTrainRoundResult(metrics=metrics, mix_meta=None)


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
    """Play new games into ``buffer``, then return the legacy metrics dict.

    Use :func:`run_selfplay_joint_train_round_detailed` when callers need the
    additive :class:`MixedSelfPlayBatchMeta` for mixed self-play/replay/corpus rounds.
    """
    return run_selfplay_joint_train_round_detailed(
        model,
        optimizer,
        buffer,
        white,
        black,
        joint_weights=joint_weights,
        device=device,
        model_config=model_config,
        train_config=train_config,
    ).metrics
