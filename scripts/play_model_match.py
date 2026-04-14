"""Watch a bounded game between checkpoint-backed model selectors."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

import chess
import torch

from neuralchessengine.selfplay import SelfPlayConfig, game_history_to_pgn_string, play_selfplay_game
from neuralchessengine.selfplay.watch import checkpoint_labels, format_move_log, load_model_match_selectors


def _resolve_checkpoint(
    *,
    shared_checkpoint: Path | None,
    side_checkpoint: Path | None,
    side_name: str,
) -> Path:
    checkpoint = side_checkpoint or shared_checkpoint
    if checkpoint is None:
        raise SystemExit(
            f"Missing {side_name} checkpoint: provide --checkpoint or --{side_name}-checkpoint"
        )
    return checkpoint


def _resolve_steps(*, shared_steps: int | None, side_steps: int | None) -> int | None:
    return side_steps if side_steps is not None else shared_steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Play and print a model-vs-model match from checkpoints.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Shared planner checkpoint to use for both sides by default.",
    )
    parser.add_argument("--white-checkpoint", type=Path, default=None, help="White-side checkpoint override.")
    parser.add_argument("--black-checkpoint", type=Path, default=None, help="Black-side checkpoint override.")
    parser.add_argument("--device", type=str, default="cpu", help='Torch device (e.g. "cpu", "cuda:0").')
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Shared recurrent step budget override for both sides.",
    )
    parser.add_argument("--white-steps", type=int, default=None, help="White-side recurrent step override.")
    parser.add_argument("--black-steps", type=int, default=None, help="Black-side recurrent step override.")
    parser.add_argument("--max-plies", type=int, default=128, help="Ply cap for the watched game.")
    parser.add_argument("--fen", type=str, default=chess.STARTING_FEN, help="Optional custom start FEN.")
    parser.add_argument("--history-len", type=int, default=8, help="Encoded history length.")
    args = parser.parse_args()

    white_checkpoint = _resolve_checkpoint(
        shared_checkpoint=args.checkpoint,
        side_checkpoint=args.white_checkpoint,
        side_name="white",
    )
    black_checkpoint = _resolve_checkpoint(
        shared_checkpoint=args.checkpoint,
        side_checkpoint=args.black_checkpoint,
        side_name="black",
    )

    try:
        device = torch.device(args.device)
        white, black = load_model_match_selectors(
            white_checkpoint=white_checkpoint,
            black_checkpoint=black_checkpoint,
            device=device,
            white_max_recurrent_steps=_resolve_steps(shared_steps=args.steps, side_steps=args.white_steps),
            black_max_recurrent_steps=_resolve_steps(shared_steps=args.steps, side_steps=args.black_steps),
            history_len=args.history_len,
        )
        outcome = play_selfplay_game(
            white,
            black,
            config=SelfPlayConfig(start_fen=args.fen, max_plies=args.max_plies),
        )
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None

    white_label, black_label = checkpoint_labels([white_checkpoint, black_checkpoint])
    pgn = game_history_to_pgn_string(
        outcome.history,
        result=outcome.result,
        headers={
            "Event": "watch_play_demo",
            "White": white_label,
            "Black": black_label,
            "Termination": outcome.termination,
        },
    )

    print(f"White: {white_label}")
    print(f"Black: {black_label}")
    print("Move log:")
    for line in format_move_log(outcome.history):
        print(line)
    print(f"Result: {outcome.result}")
    print(f"Termination: {outcome.termination}")
    print("PGN:")
    print(pgn)


if __name__ == "__main__":
    main()
