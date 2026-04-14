"""First-move top-1 puzzle evaluation against corpus records."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.puzzle_corpus import load_puzzle_corpus
from neuralchessengine.eval.puzzle_first_move import (
    PUZZLE_FIRST_MOVE_TOP1_METRIC,
    evaluate_puzzle_csv_first_move_top1,
    evaluate_puzzle_first_move_top1,
)
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.planner_checkpoint import save_recurrent_planner_checkpoint

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "puzzles" / "lichess_sample.csv"


def test_evaluate_puzzle_first_move_top1_all_correct() -> None:
    corpus = load_puzzle_corpus(FIXTURE)

    def predict(fen: str) -> str:
        for p in corpus.puzzles:
            if p.start_fen == fen:
                return p.solution_moves[0]
        raise AssertionError(f"unexpected fen {fen!r}")

    summary = evaluate_puzzle_first_move_top1(corpus.puzzles, predict_uci=predict)
    assert summary.metric == PUZZLE_FIRST_MOVE_TOP1_METRIC
    assert summary.num_puzzles == 2
    assert summary.num_correct == 2
    assert summary.num_rejected == 0
    assert summary.accuracy == pytest.approx(1.0)


def test_evaluate_puzzle_first_move_top1_partial() -> None:
    corpus = load_puzzle_corpus(FIXTURE)

    def predict(_fen: str) -> str:
        return "e2e4"

    summary = evaluate_puzzle_first_move_top1(corpus.puzzles, predict_uci=predict)
    assert summary.num_puzzles == 2
    assert summary.num_correct == 1
    assert summary.num_rejected == 0
    assert summary.accuracy == pytest.approx(0.5)


def test_evaluate_puzzle_first_move_top1_empty() -> None:
    summary = evaluate_puzzle_first_move_top1((), predict_uci=lambda _f: "e2e4")
    assert summary.num_puzzles == 0
    assert summary.num_correct == 0
    assert summary.num_rejected == 0
    assert math.isnan(summary.accuracy)


def test_evaluate_puzzle_csv_first_move_top1_wires_checkpoint(tmp_path: Path) -> None:
    corpus = load_puzzle_corpus(FIXTURE)
    cfg = ModelConfig(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        num_recurrent_steps=2,
        dropout=0.0,
    )
    torch.manual_seed(0)
    planner = RecurrentPlanner(cfg)
    ckpt = tmp_path / "p.pt"
    save_recurrent_planner_checkpoint(planner, ckpt, model_config=cfg)
    summary = evaluate_puzzle_csv_first_move_top1(
        puzzle_csv_path=str(FIXTURE),
        checkpoint_path=str(ckpt),
        device=torch.device("cpu"),
    )
    assert summary.num_puzzles == len(corpus.puzzles)
    assert summary.num_rejected == len(corpus.rejected)
    assert summary.metric == PUZZLE_FIRST_MOVE_TOP1_METRIC
    assert 0 <= summary.num_correct <= len(corpus.puzzles)
