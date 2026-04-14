"""Run a self-training experiment with internal Elo tracking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.config import ModelConfig
from neuralchessengine.eval.internal_elo import DEFAULT_OPENING_MOVE_SEQUENCES
from neuralchessengine.training.selftrain_elo_run import SelfTrainEloRunConfig, run_selftrain_elo_run

_OPENING_SUITES: dict[str, tuple[tuple[str, ...], ...]] = {
    "default": DEFAULT_OPENING_MOVE_SEQUENCES,
    "startpos-only": ((),),
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory for checkpoints and Elo artifacts")
    parser.add_argument("--rounds", type=int, required=True, help="Number of self-training rounds this invocation")
    parser.add_argument("--eval-every", type=int, default=1, help="Train this many rounds between anchor evals")
    parser.add_argument("--games", type=int, default=1, help="Fresh self-play games per training round")
    parser.add_argument("--batch-size", type=int, default=1, help="Joint batch size for self-train steps")
    parser.add_argument("--max-plies", type=int, default=8, help="Ply cap per self-play training game")
    parser.add_argument("--max-eval-plies", type=int, default=64, help="Ply cap per anchor evaluation game")
    parser.add_argument("--games-per-opening", type=int, default=1, help="Games played per opening line (each color)")
    parser.add_argument(
        "--opening-suite",
        choices=tuple(_OPENING_SUITES.keys()),
        default="default",
        help='Opening positions for anchor eval: full built-in suite or "startpos-only" for fast runs/tests',
    )
    parser.add_argument("--steps", type=int, default=2, help="Recurrent planner steps during play")
    parser.add_argument("--device", type=str, default="cpu", help='Torch device, e.g. "cpu" or "cuda:0"')
    parser.add_argument("--resume", action="store_true", help="Resume from existing run_dir checkpoints")
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Stable id for match/rating rows (defaults to run_dir name)",
    )
    parser.add_argument(
        "--selector-mode",
        choices=("first-legal", "planner"),
        default="planner",
        help="Self-play move source for fresh training games",
    )
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-recurrent-steps", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    model_config = ModelConfig(
        d_model=args.d_model,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        num_layers=args.num_layers,
        num_recurrent_steps=args.num_recurrent_steps,
        dropout=args.dropout,
    )
    config = SelfTrainEloRunConfig(
        run_dir=args.run_dir,
        rounds=args.rounds,
        eval_every=args.eval_every,
        games=args.games,
        batch_size=args.batch_size,
        max_train_plies=args.max_plies,
        games_per_opening=args.games_per_opening,
        max_eval_plies=args.max_eval_plies,
        device=args.device,
        steps=args.steps,
        opening_move_sequences=_OPENING_SUITES[args.opening_suite],
        run_id=args.run_id,
        selector_mode=args.selector_mode,
    )

    try:
        run_summary = run_selftrain_elo_run(model_config=model_config, config=config, resume=args.resume)
    except (ValueError, FileNotFoundError, RuntimeError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc

    run_dir = args.run_dir.resolve()
    summary = {
        "run_dir": str(run_dir),
        "total_rounds_completed": run_summary["last_round"],
        "total_rating_points": run_summary["total_rating_points"],
        "rounds_run_this_invocation": run_summary["rounds_run"],
        "initial_completed_rounds": run_summary["initial_completed_rounds"],
        "match_results": str(run_dir / "elo" / "match_results.jsonl"),
        "ratings_csv": str(run_dir / "elo" / "ratings.csv"),
        "elo_curve": str(run_dir / "elo" / "elo_curve.png"),
        "opening_suite": args.opening_suite,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
