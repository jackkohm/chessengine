from dataclasses import dataclass

import chess


@dataclass(frozen=True)
class GameHistory:
    start_fen: str
    moves: tuple[str, ...]


@dataclass(frozen=True)
class HistoricalPosition:
    fen: str
    recent_moves: tuple[str, ...]
    recent_irreversible: tuple[bool, ...]


def replay_game_history(game: GameHistory, history_len: int) -> list[HistoricalPosition]:
    if history_len <= 0:
        raise ValueError("replay_game_history requires history_len >= 1")

    board = chess.Board(game.start_fen)
    positions = [HistoricalPosition(board.fen(), (), ())]
    recent_moves: list[str] = []
    recent_irreversible: list[bool] = []

    for uci in game.moves:
        move = chess.Move.from_uci(uci)
        if not board.is_legal(move):
            raise ValueError(f"illegal replay move {uci} for {board.fen()}")
        recent_moves.append(uci)
        recent_irreversible.append(board.is_irreversible(move))
        board.push(move)
        positions.append(
            HistoricalPosition(
                fen=board.fen(),
                recent_moves=tuple(recent_moves[-history_len:]),
                recent_irreversible=tuple(recent_irreversible[-history_len:]),
            )
        )

    return positions
