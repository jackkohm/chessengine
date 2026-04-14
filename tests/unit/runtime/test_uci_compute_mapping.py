"""Tests for mapping UCI :class:`~neuralchessengine.engine.uci.ComputeLimits` to model inference budgets."""

from __future__ import annotations

import chess
import pytest

from neuralchessengine.engine.uci import ComputeLimits
from neuralchessengine.runtime.uci_compute_mapping import (
    ModelInferenceBudget,
    uci_compute_limits_to_model_inference,
)


def test_bare_limits_use_default_recurrent_steps() -> None:
    board = chess.Board()
    got = uci_compute_limits_to_model_inference(
        ComputeLimits(),
        board=board,
        default_steps=5,
        max_recurrent_cap=32,
    )
    assert got == ModelInferenceBudget(
        max_recurrent_steps=5,
        use_research_microplan=False,
        post_microplan_refinement_steps=0,
    )


def test_uci_depth_maps_one_to_one_until_capped() -> None:
    board = chess.Board()
    low = uci_compute_limits_to_model_inference(
        ComputeLimits(depth=3),
        board=board,
        default_steps=4,
        max_recurrent_cap=32,
    )
    assert low.max_recurrent_steps == 3
    capped = uci_compute_limits_to_model_inference(
        ComputeLimits(depth=100),
        board=board,
        default_steps=4,
        max_recurrent_cap=16,
    )
    assert capped.max_recurrent_steps == 16


def test_movetime_derives_additional_recurrent_budget() -> None:
    board = chess.Board()
    short = uci_compute_limits_to_model_inference(
        ComputeLimits(movetime_ms=40),
        board=board,
        default_steps=2,
        max_recurrent_cap=32,
    )
    long = uci_compute_limits_to_model_inference(
        ComputeLimits(movetime_ms=400),
        board=board,
        default_steps=2,
        max_recurrent_cap=32,
    )
    assert short.max_recurrent_steps < long.max_recurrent_steps


def test_clock_time_for_side_to_move_contributes_budget() -> None:
    # White to move: wtime + winc
    w_board = chess.Board()
    assert w_board.turn == chess.WHITE
    low_clock = uci_compute_limits_to_model_inference(
        ComputeLimits(wtime_ms=300, winc_ms=0),
        board=w_board,
        default_steps=2,
        max_recurrent_cap=32,
    )
    high_clock = uci_compute_limits_to_model_inference(
        ComputeLimits(wtime_ms=6000, winc_ms=100),
        board=w_board,
        default_steps=2,
        max_recurrent_cap=32,
    )
    assert low_clock.max_recurrent_steps < high_clock.max_recurrent_steps


def test_black_clock_used_when_black_to_move() -> None:
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
    board = chess.Board(fen)
    assert board.turn == chess.BLACK
    a = uci_compute_limits_to_model_inference(
        ComputeLimits(btime_ms=5000, binc_ms=0),
        board=board,
        default_steps=2,
        max_recurrent_cap=32,
    )
    b = uci_compute_limits_to_model_inference(
        ComputeLimits(wtime_ms=5000, winc_ms=0),
        board=board,
        default_steps=2,
        max_recurrent_cap=32,
    )
    assert a.max_recurrent_steps > 2
    assert b.max_recurrent_steps == 2


@pytest.mark.parametrize(
    ("depth", "expect_research"),
    [(8, False), (12, True)],
)
def test_research_microplan_threshold(depth: int, expect_research: bool) -> None:
    board = chess.Board()
    got = uci_compute_limits_to_model_inference(
        ComputeLimits(depth=depth),
        board=board,
        default_steps=4,
        max_recurrent_cap=32,
    )
    assert got.use_research_microplan is expect_research
    if expect_research:
        assert got.post_microplan_refinement_steps >= 1


def test_infinite_without_other_hints_uses_default_steps() -> None:
    board = chess.Board()
    got = uci_compute_limits_to_model_inference(
        ComputeLimits(infinite=True),
        board=board,
        default_steps=7,
        max_recurrent_cap=32,
    )
    assert got.max_recurrent_steps == 7
