from pathlib import Path

import chess
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.planner_checkpoint import save_recurrent_planner_checkpoint
from neuralchessengine.selfplay.watch import (
    checkpoint_labels,
    format_move_log,
    load_model_match_selectors,
    load_model_move_selector_from_checkpoint,
)


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        num_recurrent_steps=3,
        dropout=0.0,
    )


def test_load_model_move_selector_from_checkpoint_defaults_to_checkpoint_steps(tmp_path) -> None:
    cfg = _tiny_config()
    torch.manual_seed(7)
    planner = RecurrentPlanner(cfg)
    ckpt = tmp_path / "planner.pt"
    save_recurrent_planner_checkpoint(planner, ckpt, model_config=cfg)

    selector = load_model_move_selector_from_checkpoint(ckpt, device=torch.device("cpu"))

    assert selector.max_recurrent_steps == cfg.num_recurrent_steps
    assert selector.history_len == 8


def test_load_model_move_selector_from_checkpoint_respects_explicit_steps(tmp_path) -> None:
    cfg = _tiny_config()
    torch.manual_seed(11)
    planner = RecurrentPlanner(cfg)
    ckpt = tmp_path / "planner.pt"
    save_recurrent_planner_checkpoint(planner, ckpt, model_config=cfg)

    selector = load_model_move_selector_from_checkpoint(
        ckpt,
        device=torch.device("cpu"),
        max_recurrent_steps=1,
        history_len=6,
    )

    assert selector.max_recurrent_steps == 1
    assert selector.history_len == 6


def test_load_model_match_selectors_reuses_loaded_planner_for_same_checkpoint(tmp_path) -> None:
    cfg = _tiny_config()
    torch.manual_seed(13)
    planner = RecurrentPlanner(cfg)
    ckpt = tmp_path / "planner.pt"
    save_recurrent_planner_checkpoint(planner, ckpt, model_config=cfg)

    white, black = load_model_match_selectors(
        white_checkpoint=ckpt,
        black_checkpoint=ckpt,
        device=torch.device("cpu"),
        white_max_recurrent_steps=1,
        black_max_recurrent_steps=2,
        history_len=6,
    )

    assert white.planner is black.planner
    assert white.max_recurrent_steps == 1
    assert black.max_recurrent_steps == 2
    assert white.history_len == 6
    assert black.history_len == 6


def test_checkpoint_labels_use_shortest_readable_unique_suffix() -> None:
    labels = checkpoint_labels(
        [
            Path("/models/white/planner.pt"),
            Path("/models/black/planner.pt"),
        ]
    )

    assert labels == ["white/planner", "black/planner"]


def test_format_move_log_emits_move_number_san_and_uci() -> None:
    history = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "g1f3"),
    )

    assert format_move_log(history) == [
        "1. e4 (e2e4)",
        "1... e5 (e7e5)",
        "2. Nf3 (g1f3)",
    ]


def test_format_move_log_respects_black_to_move_start_fen() -> None:
    history = GameHistory(
        start_fen="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        moves=("c7c5", "g1f3"),
    )

    assert format_move_log(history) == [
        "1... c5 (c7c5)",
        "2. Nf3 (g1f3)",
    ]
