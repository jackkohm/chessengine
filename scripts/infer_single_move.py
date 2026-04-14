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
    parser.add_argument("--steps", type=int, default=4, help="Max recurrent planner steps (ignored if --checkpoint)")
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
        if args.steps != planner.num_recurrent_steps:
            raise SystemExit(
                f"--steps ({args.steps}) must match checkpoint num_recurrent_steps ({planner.num_recurrent_steps})"
            )
        max_steps = planner.num_recurrent_steps
    else:
        torch.manual_seed(args.seed)
        planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=args.steps))
        planner.to(dev)
        max_steps = args.steps

    uci = infer_uci_move(planner, args.fen, device=dev, max_recurrent_steps=max_steps)
    print(uci)


if __name__ == "__main__":
    main()
