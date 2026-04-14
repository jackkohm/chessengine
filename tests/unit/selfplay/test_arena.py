import chess

from neuralchessengine.board.history import GameHistory
from neuralchessengine.selfplay.arena import SelfPlayConfig, play_selfplay_game
from neuralchessengine.selfplay.players import ScriptedMoveSelector


def test_play_selfplay_game_fools_mate_records_history_and_result() -> None:
    white = ScriptedMoveSelector(["f2f3", "g2g4"])
    black = ScriptedMoveSelector(["e7e5", "d8h4"])

    outcome = play_selfplay_game(
        white,
        black,
        config=SelfPlayConfig(start_fen=chess.STARTING_FEN, max_plies=40),
    )

    assert outcome.history == GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("f2f3", "e7e5", "g2g4", "d8h4"),
    )
    assert outcome.result == "0-1"
    assert outcome.termination == "checkmate"
    assert outcome.ply_count == 4


def test_play_selfplay_game_respects_max_plies() -> None:
    """Both sides pick the lexicographically first legal move (deterministic)."""

    class FirstLegal:
        def select_move(self, board: chess.Board) -> str:
            return min(m.uci() for m in board.legal_moves)

    outcome = play_selfplay_game(
        FirstLegal(),
        FirstLegal(),
        config=SelfPlayConfig(start_fen=chess.STARTING_FEN, max_plies=6),
    )

    assert outcome.ply_count == 6
    assert outcome.termination == "max_plies"
    assert outcome.result == "*"
    assert len(outcome.history.moves) == 6


def test_play_selfplay_game_rejects_illegal_move_from_selector() -> None:
    bad = ScriptedMoveSelector(["e2e5"])  # illegal from start

    try:
        play_selfplay_game(bad, bad, config=SelfPlayConfig())
    except ValueError as exc:
        assert "illegal" in str(exc).lower() or "not legal" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError for illegal selector move")


def test_play_selfplay_game_reports_terminal_start_position_with_zero_plies() -> None:
    terminal_start_fen = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"
    assert chess.Board(terminal_start_fen).is_checkmate()

    outcome = play_selfplay_game(
        ScriptedMoveSelector([]),
        ScriptedMoveSelector([]),
        config=SelfPlayConfig(start_fen=terminal_start_fen, max_plies=0),
    )

    assert outcome.history == GameHistory(start_fen=terminal_start_fen, moves=())
    assert outcome.result == "1-0"
    assert outcome.termination == "checkmate"
    assert outcome.ply_count == 0
