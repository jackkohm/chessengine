"""Minimal stdin/stdout UCI host (first legal move) for manual smoke checks."""

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

import chess

from neuralchessengine.engine.uci import run_uci_session


def first_legal(board: chess.Board) -> str:
    return next(iter(board.legal_moves)).uci()


def main() -> None:
    import sys

    run_uci_session(sys.stdin, sys.stdout, select_move=first_legal)


if __name__ == "__main__":
    main()
