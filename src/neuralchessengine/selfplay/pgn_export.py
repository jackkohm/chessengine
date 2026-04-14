import chess
import chess.pgn

from neuralchessengine.board.history import GameHistory


def game_history_to_pgn_string(
    history: GameHistory,
    *,
    result: str,
    headers: dict[str, str] | None = None,
) -> str:
    """Serialize a :class:`GameHistory` to a single-game PGN string."""

    game = chess.pgn.Game()
    game.headers["Result"] = result
    if headers:
        for key, value in headers.items():
            game.headers[key] = value

    board = chess.Board(history.start_fen)
    node = game
    for uci in history.moves:
        move = chess.Move.from_uci(uci)
        if not board.is_legal(move):
            raise ValueError(f"illegal move {uci!r} when building PGN from history")
        node = node.add_variation(move)
        board.push(move)

    return str(game)
