"""Stdin/stdout UCI host using :class:`~neuralchessengine.model.recurrent.RecurrentPlanner` inference.

Loads weights from ``--checkpoint`` (recommended) or uses ``--random-init`` for an
explicit untrained planner (debug only).
"""

from __future__ import annotations

import argparse
import sys

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.engine.uci import run_uci_session
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.planner_checkpoint import load_recurrent_planner_checkpoint
from neuralchessengine.runtime.uci_model_session import create_model_bounded_move_selector


def main() -> None:
    parser = argparse.ArgumentParser(description="Model-backed UCI engine (stdin/stdout).")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Planner checkpoint from neuralchessengine.runtime.planner_checkpoint",
    )
    parser.add_argument(
        "--random-init",
        action="store_true",
        help="Do not load weights; use a fresh planner (explicit debug fallback).",
    )
    parser.add_argument("--device", type=str, default="cpu", help='Torch device (e.g. "cpu", "cuda:0")')
    parser.add_argument(
        "--default-steps",
        type=int,
        default=None,
        help="Bare-go default recurrent budget / random-init architecture depth (checkpoint default: planner depth)",
    )
    parser.add_argument(
        "--max-recurrent-cap",
        type=int,
        default=32,
        help="Upper bound for UCI-mapped recurrent steps",
    )
    parser.add_argument("--history-len", type=int, default=8, help="Encoded history length")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed when using --random-init")
    parser.add_argument("--engine-name", type=str, default="NeuralChessEngine")
    parser.add_argument("--engine-author", type=str, default="neuralchessengine")
    args = parser.parse_args()

    if args.checkpoint and args.random_init:
        raise SystemExit("Use only one of --checkpoint or --random-init")
    if not args.checkpoint and not args.random_init:
        raise SystemExit("Provide --checkpoint PATH or --random-init")

    dev = torch.device(args.device)

    if args.checkpoint:
        planner = load_recurrent_planner_checkpoint(args.checkpoint, device=dev)
        default_steps = args.default_steps if args.default_steps is not None else planner.num_recurrent_steps
    else:
        torch.manual_seed(args.seed)
        default_steps = args.default_steps if args.default_steps is not None else 4
        if default_steps < 1:
            raise SystemExit("--default-steps must be >= 1 when using --random-init")
        planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=default_steps))
        planner.to(dev)

    if default_steps < 1:
        raise SystemExit("--default-steps must be >= 1")

    pick = create_model_bounded_move_selector(
        planner,
        dev,
        history_len=args.history_len,
        default_steps=default_steps,
        max_recurrent_cap=args.max_recurrent_cap,
    )
    run_uci_session(
        sys.stdin,
        sys.stdout,
        select_move=pick,
        engine_name=args.engine_name,
        engine_author=args.engine_author,
    )


if __name__ == "__main__":
    main()
