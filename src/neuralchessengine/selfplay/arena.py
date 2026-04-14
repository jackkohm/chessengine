from dataclasses import dataclass
from typing import Protocol

import chess

from neuralchessengine.board.history import GameHistory
from neuralchessengine.selfplay.types import SelfPlayOutcome


class MoveSelector(Protocol):
    def select_move(self, board: chess.Board) -> str: ...


@dataclass(frozen=True)
class SelfPlayConfig:
    start_fen: str = chess.STARTING_FEN
    max_plies: int = 512


def _termination_after_game_over(board: chess.Board) -> str:
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient_material"
    if board.is_seventyfive_moves():
        return "seventy_five_moves"
    if board.is_fivefold_repetition():
        return "fivefold_repetition"
    return "draw"


def _terminal_outcome(board: chess.Board, *, start_fen: str, moves: list[str]) -> SelfPlayOutcome:
    return SelfPlayOutcome(
        history=GameHistory(start_fen=start_fen, moves=tuple(moves)),
        result=board.result(),
        termination=_termination_after_game_over(board),
        ply_count=len(moves),
    )


def play_selfplay_game(
    white: MoveSelector,
    black: MoveSelector,
    *,
    config: SelfPlayConfig | None = None,
) -> SelfPlayOutcome:
    """Play a single game from ``config.start_fen`` for at most ``config.max_plies`` plies."""

    cfg = config or SelfPlayConfig()
    if cfg.max_plies < 0:
        raise ValueError("max_plies must be non-negative")

    board = chess.Board(cfg.start_fen)
    moves: list[str] = []

    if board.is_game_over():
        return _terminal_outcome(board, start_fen=cfg.start_fen, moves=moves)

    for _ in range(cfg.max_plies):
        selector = white if board.turn else black
        uci = selector.select_move(board)
        move = chess.Move.from_uci(uci)
        if not board.is_legal(move):
            raise ValueError(f"illegal move {uci!r} for position {board.fen()}")
        board.push(move)
        moves.append(uci)

        if board.is_game_over():
            return _terminal_outcome(board, start_fen=cfg.start_fen, moves=moves)

    return SelfPlayOutcome(
        history=GameHistory(start_fen=cfg.start_fen, moves=tuple(moves)),
        result="*",
        termination="max_plies",
        ply_count=len(moves),
    )
