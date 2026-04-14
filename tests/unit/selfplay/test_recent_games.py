import chess

from neuralchessengine.board.history import GameHistory
from neuralchessengine.selfplay.buffer import RecentGamesBuffer
from neuralchessengine.selfplay.types import SelfPlayOutcome


def test_recent_games_buffer_evicts_oldest_at_capacity() -> None:
    buf = RecentGamesBuffer(capacity=2)

    a = SelfPlayOutcome(
        history=GameHistory(start_fen="8/8/8/8/8/8/8/8 w - - 0 1", moves=()),
        result="*",
        termination="max_plies",
        ply_count=0,
    )
    b = SelfPlayOutcome(
        history=GameHistory(start_fen="8/8/8/8/8/8/8/8 w - - 0 1", moves=("a1a2",)),
        result="*",
        termination="max_plies",
        ply_count=1,
    )
    c = SelfPlayOutcome(
        history=GameHistory(start_fen="8/8/8/8/8/8/8/8 w - - 0 1", moves=("a1a2", "a7a6")),
        result="*",
        termination="max_plies",
        ply_count=2,
    )

    buf.push(a)
    buf.push(b)
    buf.push(c)

    games = buf.as_tuple()
    assert len(games) == 2
    assert games[0].history.moves == ("a1a2",)
    assert games[1].history.moves == ("a1a2", "a7a6")


def test_recent_games_buffer_iteration_order_is_oldest_first() -> None:
    buf = RecentGamesBuffer(capacity=10)
    first = SelfPlayOutcome(
        history=GameHistory(chess.STARTING_FEN, ("e2e4",)),
        result="*",
        termination="max_plies",
        ply_count=1,
    )
    second = SelfPlayOutcome(
        history=GameHistory(chess.STARTING_FEN, ("d2d4",)),
        result="*",
        termination="max_plies",
        ply_count=1,
    )
    buf.push(first)
    buf.push(second)
    assert list(buf) == [first, second]
