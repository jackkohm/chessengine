"""Bounded UCI host loop with an injectable move selector (no external engine process)."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import TextIO

import chess

MoveSelector = Callable[[chess.Board], str]
BoundedMoveSelector = Callable[[chess.Board, "ComputeLimits"], str]


def _write_line(stdout: TextIO, line: str) -> None:
    stdout.write(line + "\n")
    stdout.flush()


@dataclass(frozen=True, slots=True)
class ComputeLimits:
    """Structured compute budget from a UCI ``go`` command (partial / bounded surface)."""

    movetime_ms: int = 0
    depth: int | None = None
    wtime_ms: int | None = None
    btime_ms: int | None = None
    winc_ms: int | None = None
    binc_ms: int | None = None
    infinite: bool = False


def _safe_nonneg_ms(token: str) -> int:
    try:
        return max(int(token), 0)
    except ValueError:
        return 0


def _safe_optional_clock_ms(token: str) -> int | None:
    try:
        return max(int(token), 0)
    except ValueError:
        return None


def _safe_depth(token: str) -> int | None:
    try:
        d = int(token)
    except ValueError:
        return None
    if d <= 0:
        return None
    return d


def parse_go_compute_limits(line: str) -> ComputeLimits:
    """Parse bounded fields from a UCI ``go ...`` line.

    Unknown tokens are skipped. Malformed numeric pairs fall back to safe defaults
    so hostile GUI input cannot crash this host loop.
    """
    parts = line.split()
    if not parts or parts[0] != "go":
        return ComputeLimits()

    movetime_ms = 0
    depth: int | None = None
    wtime_ms: int | None = None
    btime_ms: int | None = None
    winc_ms: int | None = None
    binc_ms: int | None = None
    infinite = False

    i = 1
    while i < len(parts):
        tok = parts[i]
        if tok == "infinite":
            infinite = True
            i += 1
            continue
        if tok == "ponder":
            i += 1
            continue
        if tok == "movetime" and i + 1 < len(parts):
            movetime_ms = _safe_nonneg_ms(parts[i + 1])
            i += 2
            continue
        if tok == "depth" and i + 1 < len(parts):
            depth = _safe_depth(parts[i + 1])
            i += 2
            continue
        if tok == "wtime" and i + 1 < len(parts):
            wtime_ms = _safe_optional_clock_ms(parts[i + 1])
            i += 2
            continue
        if tok == "btime" and i + 1 < len(parts):
            btime_ms = _safe_optional_clock_ms(parts[i + 1])
            i += 2
            continue
        if tok == "winc" and i + 1 < len(parts):
            winc_ms = _safe_optional_clock_ms(parts[i + 1])
            i += 2
            continue
        if tok == "binc" and i + 1 < len(parts):
            binc_ms = _safe_optional_clock_ms(parts[i + 1])
            i += 2
            continue
        i += 1

    return ComputeLimits(
        movetime_ms=movetime_ms,
        depth=depth,
        wtime_ms=wtime_ms,
        btime_ms=btime_ms,
        winc_ms=winc_ms,
        binc_ms=binc_ms,
        infinite=infinite,
    )


def _selector_limits_mode(select_move: Callable[..., str]) -> str | None:
    try:
        sig = inspect.signature(select_move)
    except (TypeError, ValueError):
        return None
    parameters = list(sig.parameters.values())
    positional = [
        p
        for p in parameters
        if p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        return "positional"
    if any(p.kind == inspect.Parameter.KEYWORD_ONLY and p.name == "limits" for p in parameters):
        return "keyword"
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters):
        return "keyword"
    return None


def _invoke_select_move(
    select_move: MoveSelector | BoundedMoveSelector,
    board: chess.Board,
    limits: ComputeLimits,
) -> str:
    limits_mode = _selector_limits_mode(select_move)
    if limits_mode == "positional":
        return select_move(board, limits)
    if limits_mode == "keyword":
        return select_move(board, limits=limits)
    return select_move(board)


def _apply_position(line: str, board: chess.Board) -> None:
    """Parse UCI ``position ...`` into *board*."""
    rest = line.strip()
    if not rest.startswith("position "):
        msg = f"Expected line to start with 'position ', got {line!r}"
        raise ValueError(msg)
    rest = rest.removeprefix("position ").strip()
    if rest.startswith("startpos"):
        board.reset()
        tail = rest.removeprefix("startpos").strip()
        if tail.startswith("moves "):
            for u in tail.removeprefix("moves ").split():
                board.push_uci(u)
    elif rest.startswith("fen "):
        rest = rest.removeprefix("fen ")
        if " moves " in rest:
            fen_part, move_tail = rest.split(" moves ", 1)
            board.set_fen(fen_part.strip())
            for u in move_tail.split():
                board.push_uci(u)
        else:
            board.set_fen(rest.strip())
    else:
        msg = f"Unsupported position subcommand: {line!r}"
        raise ValueError(msg)


@dataclass
class UCIServer:
    """Minimal UCI command handler backed by :attr:`select_move`."""

    select_move: MoveSelector | BoundedMoveSelector
    engine_name: str = "NeuralChessEngine"
    engine_author: str = "neuralchessengine"

    def run(self, stdin: TextIO, stdout: TextIO) -> None:
        board = chess.Board()
        for raw in stdin:
            line = raw.strip()
            if not line:
                continue
            if line == "quit":
                break
            if line == "uci":
                _write_line(stdout, f"id name {self.engine_name}")
                _write_line(stdout, f"id author {self.engine_author}")
                _write_line(stdout, "uciok")
            elif line == "isready":
                _write_line(stdout, "readyok")
            elif line == "ucinewgame":
                board.reset()
            elif line.startswith("position "):
                _apply_position(line, board)
            elif line.startswith("go"):
                limits = parse_go_compute_limits(line)
                uci = _invoke_select_move(self.select_move, board, limits)
                try:
                    move = chess.Move.from_uci(uci)
                except ValueError as exc:
                    msg = f"Selector returned invalid UCI move {uci!r}"
                    raise ValueError(msg) from exc
                if move not in board.legal_moves:
                    msg = f"Selector returned {uci!r} which is not legal in this position"
                    raise ValueError(msg)
                _write_line(stdout, f"bestmove {uci}")
            # Other commands (e.g. ``stop``) ignored for this minimal surface.


def run_uci_session(
    stdin: TextIO,
    stdout: TextIO,
    select_move: MoveSelector | BoundedMoveSelector,
    *,
    engine_name: str = "NeuralChessEngine",
    engine_author: str = "neuralchessengine",
) -> None:
    """Run the UCI loop until ``quit`` or EOF."""
    server = UCIServer(
        select_move=select_move,
        engine_name=engine_name,
        engine_author=engine_author,
    )
    server.run(stdin, stdout)
