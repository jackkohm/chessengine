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

    for _ in range(cfg.max_plies):
        if board.is_game_over():
            res = board.result()
            term = _termination_after_game_over(board)
            return SelfPlayOutcome(
                history=GameHistory(start_fen=cfg.start_fen, moves=tuple(moves)),
                result=res,
                termination=term,
                ply_count=len(moves),
            )

        selector = white if board.turn else black
        uci = selector.select_move(board)
        move = chess.Move.from_uci(uci)
        if not board.is_legal(move):
            raise ValueError(f"illegal move {uci!r} for position {board.fen()}")
        board.push(move)
        moves.append(uci)

    return SelfPlayOutcome(
        history=GameHistory(start_fen=cfg.start_fen, moves=tuple(moves)),
        result="*",
        termination="max_plies",
        ply_count=len(moves),
    )
