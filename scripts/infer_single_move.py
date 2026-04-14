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
from neuralchessengine.runtime.planner_checkpoint import load_recurrent_planner_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Print one model-selected UCI move for a FEN.")
    parser.add_argument(
        "fen",
        nargs="?",
        default=chess.STARTING_FEN,
        help="FEN (default: starting position)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Max recurrent planner steps (defaults to checkpoint metadata when --checkpoint is used)",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed when not using --checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Load planner weights from a checkpoint saved by neuralchessengine.runtime.planner_checkpoint",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help='Torch device (e.g. "cpu", "cuda", "cuda:0")',
    )
    args = parser.parse_args()

    dev = torch.device(args.device)
    board = chess.Board(args.fen)
    if not board.legal_moves:
        raise SystemExit("No legal moves in position")

    if args.checkpoint:
        planner = load_recurrent_planner_checkpoint(args.checkpoint, device=dev)
        max_steps = planner.num_recurrent_steps if args.steps is None else args.steps
    else:
        torch.manual_seed(args.seed)
        max_steps = 4 if args.steps is None else args.steps
        if max_steps < 1:
            raise SystemExit("--steps must be >= 1")
        planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=max_steps))
        planner.to(dev)
    if max_steps < 1:
        raise SystemExit("--steps must be >= 1")

    uci = infer_uci_move(planner, args.fen, device=dev, max_recurrent_steps=max_steps)
    print(uci)


if __name__ == "__main__":
    main()
