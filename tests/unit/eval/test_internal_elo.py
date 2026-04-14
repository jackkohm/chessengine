import math

import pytest

from neuralchessengine.eval.internal_elo import (
    DEFAULT_OPENING_MOVE_SEQUENCES,
    opening_fens_from_move_sequences,
    relative_elo_from_record,
)


def test_opening_fens_from_move_sequences_replays_legal_positions() -> None:
    fens = opening_fens_from_move_sequences(DEFAULT_OPENING_MOVE_SEQUENCES[:3])

    assert len(fens) == 3
    assert all(isinstance(fen, str) and " " in fen for fen in fens)
    assert fens[0] == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def test_relative_elo_from_record_smooths_extremes_and_round_zero_is_zero() -> None:
    assert relative_elo_from_record(wins=0, draws=0, losses=0) == 0.0

    perfect = relative_elo_from_record(wins=10, draws=0, losses=0)
    even = relative_elo_from_record(wins=5, draws=0, losses=5)
    collapsed = relative_elo_from_record(wins=0, draws=0, losses=10)

    assert math.isfinite(perfect)
    assert even == 0.0
    assert collapsed < 0.0 < perfect


def test_opening_fens_from_move_sequences_rejects_empty_suite() -> None:
    with pytest.raises(ValueError, match="opening suite must contain at least one position"):
        opening_fens_from_move_sequences(())


def test_opening_fens_from_move_sequences_rejects_illegal_move() -> None:
    with pytest.raises(ValueError, match="illegal opening move"):
        opening_fens_from_move_sequences((("e2e5",),))


def test_relative_elo_from_record_rejects_negative_counts() -> None:
    with pytest.raises(ValueError, match="must be non-negative"):
        relative_elo_from_record(wins=-1, draws=0, losses=0)
