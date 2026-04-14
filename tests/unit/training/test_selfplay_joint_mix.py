"""Mixed fresh self-play + replay + optional PGN corpus in one bounded joint batch."""

from __future__ import annotations

import math
from pathlib import Path

import chess
import pytest
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.game_corpus import load_game_corpus
from neuralchessengine.pretrain.joint import JointPretrainWeights
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.selfplay import RecentGamesBuffer, SelfPlayConfig, SelfPlayOutcome
from neuralchessengine.selfplay.players import ScriptedMoveSelector
from neuralchessengine.training.joint_pretrain import joint_pretrain_step
from neuralchessengine.training.selfplay_joint import (
    BoundedSelfPlayJointConfig,
    SelfPlayJointMixSpec,
    compose_mixed_selfplay_joint_batch,
    run_selfplay_joint_train_round_detailed,
    run_selfplay_joint_train_round,
)
from neuralchessengine.training.train_step import build_optimizer


def test_compose_mixed_batch_fresh_only_matches_played_histories() -> None:
    buf = RecentGamesBuffer(capacity=8)
    white = ScriptedMoveSelector(["f2f3", "g2g4"])
    black = ScriptedMoveSelector(["e7e5", "d8h4"])
    mix = SelfPlayJointMixSpec(fresh_slots=1, replay_slots=0, corpus_slots=0)
    cfg = ModelConfig()
    batch, meta = compose_mixed_selfplay_joint_batch(
        buffer=buf,
        white=white,
        black=black,
        corpus_records=None,
        mix=mix,
        self_play_config=SelfPlayConfig(start_fen=chess.STARTING_FEN, max_plies=40),
        model_config=cfg,
        mask_probability=0.0,
        joint_batch_seed=7,
        replay_sampling_seed=1,
        corpus_sampling_seed=2,
    )
    assert len(buf) == 1
    assert buf.as_tuple()[0].history.moves == ("f2f3", "e7e5", "g2g4", "d8h4")
    assert meta.slot_sources == ("fresh",)
    assert meta.counts == {"fresh": 1, "replay": 0, "corpus": 0}
    assert batch.pretrain.board.square_tokens.shape[0] >= 1


def test_compose_mixed_batch_replay_only_is_deterministic() -> None:
    fixed = SelfPlayOutcome(
        history=GameHistory(start_fen=chess.STARTING_FEN, moves=("e2e4", "e7e5")),
        result="*",
        termination="max_plies",
        ply_count=2,
    )
    buf = RecentGamesBuffer(capacity=4)
    buf.push(fixed)
    mix = SelfPlayJointMixSpec(fresh_slots=0, replay_slots=2, corpus_slots=0)
    cfg = ModelConfig()
    batch_a, meta_a = compose_mixed_selfplay_joint_batch(
        buffer=buf,
        white=ScriptedMoveSelector(["e2e4"]),
        black=ScriptedMoveSelector(["e7e5"]),
        corpus_records=None,
        mix=mix,
        self_play_config=SelfPlayConfig(),
        model_config=cfg,
        mask_probability=0.0,
        joint_batch_seed=3,
        replay_sampling_seed=99,
        corpus_sampling_seed=0,
    )
    buf2 = RecentGamesBuffer(capacity=4)
    buf2.push(fixed)
    batch_b, meta_b = compose_mixed_selfplay_joint_batch(
        buffer=buf2,
        white=ScriptedMoveSelector(["e2e4"]),
        black=ScriptedMoveSelector(["e7e5"]),
        corpus_records=None,
        mix=mix,
        self_play_config=SelfPlayConfig(),
        model_config=cfg,
        mask_probability=0.0,
        joint_batch_seed=3,
        replay_sampling_seed=99,
        corpus_sampling_seed=0,
    )
    assert meta_a.slot_sources == ("replay", "replay")
    assert meta_a == meta_b
    assert torch.equal(batch_a.pretrain.board.square_tokens, batch_b.pretrain.board.square_tokens)


def test_compose_mixed_batch_corpus_and_fresh_slot_sources() -> None:
    pgn = Path("tests/fixtures/pgn/human_games.pgn")
    loaded = load_game_corpus(pgn)
    assert loaded.games
    buf = RecentGamesBuffer(capacity=4)
    white = ScriptedMoveSelector(["e2e4"])
    black = ScriptedMoveSelector(["e7e5"])
    mix = SelfPlayJointMixSpec(fresh_slots=1, replay_slots=0, corpus_slots=1)
    cfg = ModelConfig()
    batch, meta = compose_mixed_selfplay_joint_batch(
        buffer=buf,
        white=white,
        black=black,
        corpus_records=loaded.games,
        mix=mix,
        self_play_config=SelfPlayConfig(start_fen=chess.STARTING_FEN, max_plies=2),
        model_config=cfg,
        mask_probability=0.0,
        joint_batch_seed=11,
        replay_sampling_seed=0,
        corpus_sampling_seed=42,
    )
    assert len(buf) == 1
    assert meta.slot_sources == ("fresh", "corpus")
    assert meta.counts == {"fresh": 1, "replay": 0, "corpus": 1}
    assert meta.corpus_sampling_seed == 42
    assert batch.pretrain.board.square_tokens.shape[0] >= 1


def test_run_selfplay_joint_train_round_mixed_preserves_metrics_dict_api() -> None:
    pgn = Path("tests/fixtures/pgn/human_games.pgn")
    loaded = load_game_corpus(pgn)
    buf = RecentGamesBuffer(capacity=8)
    white = ScriptedMoveSelector(["e2e4", "g1f3"])
    black = ScriptedMoveSelector(["e7e5", "b8c6"])
    cfg = ModelConfig()
    model = RepresentationPretrainer(cfg)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    mix = SelfPlayJointMixSpec(fresh_slots=1, replay_slots=1, corpus_slots=1)
    train_cfg = BoundedSelfPlayJointConfig(
        new_games_per_round=1,
        batch_size=3,
        mask_probability=0.0,
        sampling_seed=0,
        joint_batch_seed=5,
        replay_sampling_seed=7,
        corpus_sampling_seed=9,
        self_play_config=SelfPlayConfig(start_fen=chess.STARTING_FEN, max_plies=4),
        mix=mix,
        corpus_records=tuple(loaded.games),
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
    assert isinstance(metrics, dict)
    assert math.isfinite(metrics["loss"])
    assert len(buf) == 1


def test_run_selfplay_joint_train_round_detailed_exposes_mix_metadata() -> None:
    pgn = Path("tests/fixtures/pgn/human_games.pgn")
    loaded = load_game_corpus(pgn)
    buf = RecentGamesBuffer(capacity=8)
    white = ScriptedMoveSelector(["e2e4", "g1f3"])
    black = ScriptedMoveSelector(["e7e5", "b8c6"])
    cfg = ModelConfig()
    model = RepresentationPretrainer(cfg)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    mix = SelfPlayJointMixSpec(fresh_slots=1, replay_slots=1, corpus_slots=1)
    train_cfg = BoundedSelfPlayJointConfig(
        new_games_per_round=1,
        batch_size=3,
        mask_probability=0.0,
        sampling_seed=0,
        joint_batch_seed=5,
        replay_sampling_seed=7,
        corpus_sampling_seed=9,
        self_play_config=SelfPlayConfig(start_fen=chess.STARTING_FEN, max_plies=4),
        mix=mix,
        corpus_records=tuple(loaded.games),
    )
    result = run_selfplay_joint_train_round_detailed(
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
    assert result.mix_meta is not None
    assert result.mix_meta.slot_sources == ("fresh", "replay", "corpus")
    assert math.isfinite(result.metrics["loss"])
    assert len(buf) == 1


def test_mix_spec_must_match_batch_and_new_games() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        BoundedSelfPlayJointConfig(
            new_games_per_round=1,
            batch_size=3,
            mix=SelfPlayJointMixSpec(fresh_slots=1, replay_slots=1, corpus_slots=0),
        )
    with pytest.raises(ValueError, match="new_games_per_round"):
        BoundedSelfPlayJointConfig(
            new_games_per_round=2,
            batch_size=3,
            mix=SelfPlayJointMixSpec(fresh_slots=1, replay_slots=1, corpus_slots=1),
        )
    with pytest.raises(ValueError, match="corpus"):
        BoundedSelfPlayJointConfig(
            new_games_per_round=0,
            batch_size=1,
            mix=SelfPlayJointMixSpec(fresh_slots=0, replay_slots=0, corpus_slots=1),
            corpus_records=None,
        )
