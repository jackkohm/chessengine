import chess
import chess.pgn
from io import StringIO

from neuralchessengine.board.history import GameHistory
from neuralchessengine.selfplay.pgn_export import game_history_to_pgn_string


def test_game_history_to_pgn_string_round_trips_fools_mate() -> None:
    history = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("f2f3", "e7e5", "g2g4", "d8h4"),
    )
    pgn_text = game_history_to_pgn_string(
        history,
        result="0-1",
        headers={"White": "TestW", "Black": "TestB"},
    )

    game = chess.pgn.read_game(StringIO(pgn_text))
    assert game is not None
    assert game.headers["Result"] == "0-1"
    assert game.headers["White"] == "TestW"
    assert [m.uci() for m in game.mainline_moves()] == ["f2f3", "e7e5", "g2g4", "d8h4"]
