"""Smoke: single FEN → one UCI move via :class:`~neuralchessengine.runtime.engine_move_selector.ModelMoveSelector`."""

from __future__ import annotations

import argparse

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

import chess
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.engine_move_selector import infer_uci_move


def main() -> None:
    parser = argparse.ArgumentParser(description="Print one model-selected UCI move for a FEN.")
    parser.add_argument(
        "fen",
        nargs="?",
        default=chess.STARTING_FEN,
        help="FEN (default: starting position)",
    )
    parser.add_argument("--steps", type=int, default=4, help="Max recurrent planner steps")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for reproducibility")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    board = chess.Board(args.fen)
    if not board.legal_moves:
        raise SystemExit("No legal moves in position")

    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=max(8, args.steps)))
    uci = infer_uci_move(planner, args.fen, device=torch.device("cpu"), max_recurrent_steps=args.steps)
    print(uci)


if __name__ == "__main__":
    main()
