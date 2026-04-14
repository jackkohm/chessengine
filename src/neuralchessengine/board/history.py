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


def historical_position_from_board(board: chess.Board, history_len: int) -> HistoricalPosition:
    """Build a :class:`HistoricalPosition` for ``board`` using ``move_stack`` when available.

    If ``board.move_stack`` is empty (bare FEN or no replay context), returns the current
    ``fen`` with empty ``recent_moves`` / ``recent_irreversible``, matching
    :func:`~neuralchessengine.board.encoding.encode_fens` history slots.

    Otherwise reconstructs the line from the root position (after undoing pushes on a
    copy), wraps it as a :class:`GameHistory`, and returns the final entry from
    :func:`replay_game_history` so move order and irreversible flags align with training.
    """
    if history_len <= 0:
        raise ValueError("historical_position_from_board requires history_len >= 1")
    if not board.move_stack:
        return HistoricalPosition(board.fen(), (), ())
    replay_board = board.copy()
    ucis: list[str] = []
    while replay_board.move_stack:
        ucis.append(replay_board.pop().uci())
    ucis.reverse()
    start_fen = replay_board.fen()
    game = GameHistory(start_fen, tuple(ucis))
    return replay_game_history(game, history_len)[-1]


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
