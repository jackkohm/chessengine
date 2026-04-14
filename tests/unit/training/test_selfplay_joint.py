"""Bounded self-play → replay buffer → joint pretrain step (CPU, deterministic selectors)."""

from __future__ import annotations

import math
import random

import chess
import pytest
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.joint import JointPretrainWeights
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.selfplay import RecentGamesBuffer, SelfPlayConfig, SelfPlayOutcome
from neuralchessengine.selfplay.arena import play_selfplay_game
from neuralchessengine.selfplay.players import ScriptedMoveSelector
from neuralchessengine.training.joint_pretrain import joint_pretrain_step
from neuralchessengine.training.selfplay_joint import (
    BoundedSelfPlayJointConfig,
    run_selfplay_joint_train_round,
    sample_game_histories_from_buffer,
)
from neuralchessengine.training.train_step import build_optimizer


def test_sample_game_histories_from_buffer_empty_raises() -> None:
    buf = RecentGamesBuffer(capacity=4)
    with pytest.raises(ValueError, match="empty"):
        sample_game_histories_from_buffer(buf, batch_size=1, rng=random.Random(0))


def test_bounded_selfplay_joint_config_requires_real_mask_probability() -> None:
    with pytest.raises(ValueError, match="mask_probability"):
        BoundedSelfPlayJointConfig(mask_probability=-0.01)
    with pytest.raises(ValueError, match="mask_probability"):
        BoundedSelfPlayJointConfig(mask_probability=1.01)


def test_run_selfplay_joint_train_round_generates_data_and_returns_metrics() -> None:
    buf = RecentGamesBuffer(capacity=8)
    white = ScriptedMoveSelector(["f2f3", "g2g4"])
    black = ScriptedMoveSelector(["e7e5", "d8h4"])
    cfg = ModelConfig()
    model = RepresentationPretrainer(cfg)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    train_cfg = BoundedSelfPlayJointConfig(
        new_games_per_round=1,
        batch_size=1,
        mask_probability=0.0,
        sampling_seed=42,
        joint_batch_seed=7,
        self_play_config=SelfPlayConfig(start_fen=chess.STARTING_FEN, max_plies=40),
    )
    metrics = run_selfplay_joint_train_round(
        model,
        optimizer,
        buf,
        white,
        black,
        joint_weights=JointPretrainWeights(),
        device=torch.device("cpu"),
        model_config=cfg,
        train_config=train_cfg,
    )
    assert len(buf) == 1
    assert buf.as_tuple()[0].history.moves == ("f2f3", "e7e5", "g2g4", "d8h4")
    assert isinstance(metrics, dict)
    assert math.isfinite(metrics["loss"])
    assert "masked_square_loss" in metrics


def test_run_selfplay_joint_train_round_replays_buffer_without_new_games() -> None:
    """Training step must consume replayed histories when no new games are generated."""
    fixed = SelfPlayOutcome(
        history=GameHistory(start_fen=chess.STARTING_FEN, moves=("e2e4", "e7e5")),
        result="*",
        termination="max_plies",
        ply_count=2,
    )
    buf = RecentGamesBuffer(capacity=4)
    buf.push(fixed)
    cfg = ModelConfig()
    model = RepresentationPretrainer(cfg)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    train_cfg = BoundedSelfPlayJointConfig(
        new_games_per_round=0,
        batch_size=1,
        mask_probability=0.0,
        sampling_seed=99,
        joint_batch_seed=3,
        self_play_config=SelfPlayConfig(),
    )
    white = ScriptedMoveSelector(["e2e4"])
    black = ScriptedMoveSelector(["e7e5"])
    metrics = run_selfplay_joint_train_round(
        model,
        optimizer,
        buf,
        white,
        black,
        joint_weights=JointPretrainWeights(),
        device=torch.device("cpu"),
        model_config=cfg,
        train_config=train_cfg,
    )
    assert len(buf) == 1
    assert isinstance(metrics, dict)
    assert math.isfinite(metrics["loss"])
    # Selectors must not run when new_games_per_round is 0
    assert white._planned == ["e2e4"]
    assert black._planned == ["e7e5"]


def test_sampling_from_buffer_is_deterministic_for_same_rng_seed() -> None:
    buf = RecentGamesBuffer(capacity=2)
    a = SelfPlayOutcome(
        history=GameHistory(start_fen=chess.STARTING_FEN, moves=("e2e4",)),
        result="*",
        termination="max_plies",
        ply_count=1,
    )
    b = SelfPlayOutcome(
        history=GameHistory(start_fen=chess.STARTING_FEN, moves=("d2d4",)),
        result="*",
        termination="max_plies",
        ply_count=1,
    )
    buf.push(a)
    buf.push(b)
    g1 = sample_game_histories_from_buffer(buf, batch_size=3, rng=random.Random(123))
    g2 = sample_game_histories_from_buffer(buf, batch_size=3, rng=random.Random(123))
    assert g1 == g2
    assert len(g1) == 3


def test_joint_step_consumed_selfplay_not_synthetic_fixture() -> None:
    """Guardrail: metrics must come from joint_pretrain_step on a batch built from buffer histories."""
    buf = RecentGamesBuffer(capacity=2)
    outcome = play_selfplay_game(
        ScriptedMoveSelector(["f2f3", "g2g4"]),
        ScriptedMoveSelector(["e7e5", "d8h4"]),
        config=SelfPlayConfig(start_fen=chess.STARTING_FEN, max_plies=40),
    )
    buf.push(outcome)
    games = sample_game_histories_from_buffer(buf, batch_size=1, rng=random.Random(0))
    assert games[0] == outcome.history
    cfg = ModelConfig()
    from neuralchessengine.pretrain.joint import build_joint_pretrain_batch

    batch = build_joint_pretrain_batch(
        games, history_len=cfg.history_len, mask_probability=0.0, seed=1
    )
    model = RepresentationPretrainer(cfg)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    metrics = joint_pretrain_step(
        model, optimizer, batch, device=torch.device("cpu"), weights=JointPretrainWeights()
    )
    assert math.isfinite(metrics["loss"])
