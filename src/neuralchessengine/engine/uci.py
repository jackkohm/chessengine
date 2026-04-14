"""Bounded UCI host loop with an injectable move selector (no external engine process)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TextIO

import chess

MoveSelector = Callable[[chess.Board], str]


def _write_line(stdout: TextIO, line: str) -> None:
    stdout.write(line + "\n")
    stdout.flush()


def _parse_go_movetime_ms(line: str) -> int:
    """Return movetime in milliseconds from a ``go ...`` command (0 if absent).

    Invalid or negative values are treated as zero so malformed GUI input cannot
    crash this bounded host loop.
    """
    parts = line.split()
    ms = 0
    i = 1
    while i < len(parts):
        if parts[i] == "movetime" and i + 1 < len(parts):
            try:
                ms = max(int(parts[i + 1]), 0)
            except ValueError:
                ms = 0
            i += 2
        else:
            i += 1
    return ms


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

    select_move: MoveSelector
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
                movetime_ms = _parse_go_movetime_ms(line)
                if movetime_ms > 0:
                    time.sleep(movetime_ms / 1000.0)
                uci = self.select_move(board)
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
    select_move: MoveSelector,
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
