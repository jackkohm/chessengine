"""Tests for the bounded UCI host loop (injectable move selector, in-memory IO)."""

from __future__ import annotations

import io
import time
from typing import Callable

import chess
import pytest

from neuralchessengine.engine.uci import (
    ComputeLimits,
    UCIServer,
    parse_go_compute_limits,
    run_uci_session,
)


def _lines(s: str) -> list[str]:
    return [ln for ln in s.strip().splitlines() if ln.strip()]


def _session(
    commands: str,
    select_move: Callable[..., str],
) -> str:
    stdin = io.StringIO(commands)
    stdout = io.StringIO()
    run_uci_session(stdin, stdout, select_move=select_move)
    return stdout.getvalue()


def test_uci_and_isready_output() -> None:
    out = _session(
        "uci\nisready\nquit\n",
        select_move=lambda b: chess.Move.from_uci("e2e4").uci(),
    )
    lines = _lines(out)
    assert "id name NeuralChessEngine" in lines
    assert "id author neuralchessengine" in lines
    assert "uciok" in lines
    assert "readyok" in lines


def test_ucinewgame_then_go_bestmove() -> None:
    moves: list[str] = []

    def pick(board: chess.Board) -> str:
        uci = chess.Move.from_uci("e2e4").uci()
        moves.append(uci)
        return uci

    out = _session(
        "ucinewgame\nposition startpos\ngo\nquit\n",
        select_move=pick,
    )
    assert "bestmove e2e4" in out
    assert moves == ["e2e4"]


def test_position_fen_and_moves() -> None:
    # After 1.e4 e5 — White to move
    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"

    def pick(board: chess.Board) -> str:
        m = chess.Move.from_uci("g1f3")
        assert m in board.legal_moves
        return m.uci()

    out = _session(
        f"position fen {fen}\ngo\nquit\n",
        select_move=pick,
    )
    assert "bestmove g1f3" in out


def test_position_startpos_with_move_sequence() -> None:
    def pick(board: chess.Board) -> str:
        assert board.fen().split()[0] == "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR"
        return chess.Move.from_uci("g1f3").uci()

    out = _session(
        "position startpos moves e2e4 e7e5\ngo\nquit\n",
        select_move=pick,
    )
    assert "bestmove g1f3" in out


def test_parse_go_compute_limits_movetime_depth_and_clocks() -> None:
    lim = parse_go_compute_limits("go movetime 40 depth 12 wtime 1000 btime 900 winc 3 binc 7")
    assert lim.movetime_ms == 40
    assert lim.depth == 12
    assert lim.wtime_ms == 1000
    assert lim.btime_ms == 900
    assert lim.winc_ms == 3
    assert lim.binc_ms == 7
    assert lim.infinite is False


def test_parse_go_compute_limits_bare_go() -> None:
    lim = parse_go_compute_limits("go")
    assert lim == ComputeLimits()


def test_parse_go_compute_limits_infinite_and_ponder() -> None:
    lim = parse_go_compute_limits("go ponder infinite movetime 40")
    assert lim.movetime_ms == 40
    assert lim.infinite is True


def test_parse_go_compute_limits_invalid_movetime_depth() -> None:
    assert parse_go_compute_limits("go movetime nope").movetime_ms == 0
    assert parse_go_compute_limits("go movetime -5").movetime_ms == 0
    lim = parse_go_compute_limits("go depth nope")
    assert lim.depth is None


@pytest.mark.parametrize("command", ["go movetime nope", "go movetime -40"])
def test_go_movetime_invalid_values_still_bestmove(
    command: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(time, "sleep", fake_sleep)

    out = _session(
        f"position startpos\n{command}\nquit\n",
        select_move=lambda b: chess.Move.from_uci("e2e4").uci(),
    )
    assert "bestmove e2e4" in out
    assert sleeps == []


def test_go_movetime_passed_to_bounded_selector_no_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    seen: list[ComputeLimits] = []

    def pick(board: chess.Board, limits: ComputeLimits) -> str:
        seen.append(limits)
        return chess.Move.from_uci("e2e4").uci()

    out = _session(
        "position startpos\ngo movetime 40\nquit\n",
        select_move=pick,
    )
    assert "bestmove e2e4" in out
    assert sleeps == []
    assert seen == [ComputeLimits(movetime_ms=40)]


def test_go_depth_passed_to_bounded_selector() -> None:
    seen: list[ComputeLimits] = []

    def pick(board: chess.Board, limits: ComputeLimits) -> str:
        seen.append(limits)
        return chess.Move.from_uci("e2e4").uci()

    out = _session("position startpos\ngo depth 6\nquit\n", select_move=pick)
    assert "bestmove e2e4" in out
    assert seen == [ComputeLimits(depth=6)]


def test_go_limits_passed_to_keyword_only_selector() -> None:
    seen: list[ComputeLimits] = []

    def pick(board: chess.Board, *, limits: ComputeLimits) -> str:
        seen.append(limits)
        return chess.Move.from_uci("e2e4").uci()

    out = _session(
        "position startpos\ngo movetime 25 depth 4\nquit\n",
        select_move=pick,
    )
    assert "bestmove e2e4" in out
    assert seen == [ComputeLimits(movetime_ms=25, depth=4)]


def test_one_arg_selector_backward_compatible_with_go_limits() -> None:
    """Legacy ``(board) -> uci`` selectors must keep working; they never see limits."""

    def pick(board: chess.Board) -> str:
        return chess.Move.from_uci("e2e4").uci()

    out = _session(
        "position startpos\ngo movetime 99 depth 3\nquit\n",
        select_move=pick,
    )
    assert "bestmove e2e4" in out


def test_illegal_selector_move_raises() -> None:
    stdin = io.StringIO("position startpos\ngo\nquit\n")
    stdout = io.StringIO()

    def bad(_: chess.Board) -> str:
        return "h7h8"

    with pytest.raises(ValueError, match="not legal"):
        run_uci_session(stdin, stdout, select_move=bad)


def test_invalid_selector_uci_raises_clear_error() -> None:
    stdin = io.StringIO("position startpos\ngo\nquit\n")
    stdout = io.StringIO()

    with pytest.raises(ValueError, match="invalid UCI move"):
        run_uci_session(stdin, stdout, select_move=lambda _: "not_uci")


def test_uci_server_class_runs_until_quit() -> None:
    stdin = io.StringIO("uci\nquit\n")
    stdout = io.StringIO()
    server = UCIServer(select_move=lambda b: "e2e4")
    server.run(stdin, stdout)
    assert "uciok" in stdout.getvalue()


def test_run_uci_session_stops_cleanly_on_eof() -> None:
    out = _session("uci\nisready\n", select_move=lambda b: "e2e4")
    assert "uciok" in out
    assert "readyok" in out


def test_empty_lines_are_ignored() -> None:
    out = _session(
        "\nuci\n\nisready\n\nquit\n",
        select_move=lambda b: "e2e4",
    )
    assert "uciok" in out and "readyok" in out

