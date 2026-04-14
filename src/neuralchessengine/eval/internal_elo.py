"""Helpers for internal relative Elo evaluation against a fixed anchor."""

from __future__ import annotations

import math
from collections.abc import Sequence

import chess

DEFAULT_OPENING_MOVE_SEQUENCES: tuple[tuple[str, ...], ...] = (
    (),
    ("e2e4", "e7e5", "g1f3", "b8c6"),
    ("d2d4", "d7d5", "c2c4", "e7e6"),
    ("c2c4", "e7e5", "b1c3", "g8f6"),
    ("g1f3", "d7d5", "g2g3", "c7c6"),
)


def opening_fens_from_move_sequences(
    move_sequences: Sequence[Sequence[str]],
) -> tuple[str, ...]:
    fens: list[str] = []
    for sequence in move_sequences:
        board = chess.Board()
        for uci in sequence:
            move = chess.Move.from_uci(uci)
            if not board.is_legal(move):
                raise ValueError(f"illegal opening move {uci!r} for sequence {tuple(sequence)!r}")
            board.push(move)
        fens.append(board.fen())
    if not fens:
        raise ValueError("opening suite must contain at least one position")
    return tuple(fens)


def relative_elo_from_record(*, wins: int, draws: int, losses: int) -> float:
    for name, value in (("wins", wins), ("draws", draws), ("losses", losses)):
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
    games = wins + draws + losses
    if games == 0:
        return 0.0
    points = wins + 0.5 * draws
    score_hat = (points + 1.0) / (games + 2.0)
    return 400.0 * math.log10(score_hat / (1.0 - score_hat))
