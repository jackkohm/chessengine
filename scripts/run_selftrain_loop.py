"""Run multi-round self-training and keep latest pretrainer/planner checkpoints updated."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

import chess

from neuralchessengine.config import ModelConfig
from neuralchessengine.training.selftrain_loop import DEFAULT_LEARNING_RATE, SelfTrainLoopConfig, run_selftrain_loop


def _model_config_overrides_from_args(args: argparse.Namespace) -> dict[str, object]:
    overrides: dict[str, object] = {}
    for field_name in (
        "d_model",
        "num_heads",
        "ffn_dim",
        "num_layers",
        "num_recurrent_steps",
        "dropout",
    ):
        value = getattr(args, field_name)
        if value is not None:
            overrides[field_name] = value
    return overrides


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=4, help="Number of self-training rounds to run")
    parser.add_argument("--games", type=int, default=2, help="Fresh self-play games per round")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Joint batch size when not using replay/corpus mix slots",
    )
    parser.add_argument("--max-plies", type=int, default=16, help="Ply cap per self-play game")
    parser.add_argument("--mask-probability", type=float, default=0.1, help="Mask probability for joint batch")
    parser.add_argument(
        "--selector-mode",
        choices=("first-legal", "planner"),
        default="planner",
        help="Self-play move source for fresh games",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help=(
            "AdamW learning rate "
            f"(fresh runs default to {DEFAULT_LEARNING_RATE:g}; resumed runs keep checkpoint LR unless set)"
        ),
    )
    parser.add_argument("--device", type=str, default="cpu", help='Torch device, e.g. "cpu" or "cuda:0"')
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume self-training state from --pretrainer-checkpoint before running new rounds",
    )
    parser.add_argument("--pretrainer-checkpoint", type=Path, required=True, help="Latest pretrainer checkpoint path")
    parser.add_argument("--planner-checkpoint", type=Path, required=True, help="Latest exported planner checkpoint path")
    parser.add_argument("--round-metrics", type=Path, required=True, help="JSONL path for round-by-round metrics")
    parser.add_argument("--sampling-seed", type=int, default=0, help="Base replay sampling seed")
    parser.add_argument("--joint-batch-seed", type=int, default=1, help="Base joint batch seed")
    parser.add_argument("--replay-sampling-seed", type=int, default=None, help="Optional base replay-only seed")
    parser.add_argument("--corpus-sampling-seed", type=int, default=None, help="Optional base corpus sampling seed")
    parser.add_argument("--buffer-capacity", type=int, default=None, help="Replay buffer capacity (default: auto)")
    parser.add_argument("--start-fen", type=str, default=chess.STARTING_FEN, help="Root position for self-play")
    parser.add_argument("--replay-slots", type=int, default=0, help="Replay samples per mixed round")
    parser.add_argument("--corpus-slots", type=int, default=0, help="Corpus samples per mixed round")
    parser.add_argument("--pgn", type=Path, default=None, help="Optional PGN corpus path for corpus slots")
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--ffn-dim", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--num-recurrent-steps", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    model_config_overrides = _model_config_overrides_from_args(args)
    model_config = None if args.resume else ModelConfig(**model_config_overrides)
    loop_config = SelfTrainLoopConfig(
        rounds=args.rounds,
        new_games_per_round=args.games,
        batch_size=args.batch_size,
        max_plies=args.max_plies,
        mask_probability=args.mask_probability,
        selector_mode=args.selector_mode,
        learning_rate=args.learning_rate,
        sampling_seed=args.sampling_seed,
        joint_batch_seed=args.joint_batch_seed,
        replay_sampling_seed=args.replay_sampling_seed,
        corpus_sampling_seed=args.corpus_sampling_seed,
        buffer_capacity=args.buffer_capacity,
        start_fen=args.start_fen,
        replay_slots=args.replay_slots,
        corpus_slots=args.corpus_slots,
        pgn_path=args.pgn,
    )

    try:
        records = run_selftrain_loop(
            model_config=model_config,
            loop_config=loop_config,
            pretrainer_checkpoint_path=args.pretrainer_checkpoint,
            planner_checkpoint_path=args.planner_checkpoint,
            round_metrics_path=args.round_metrics,
            device=args.device,
            resume=args.resume,
            model_config_overrides=model_config_overrides if args.resume else None,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    total_rounds_completed = records[-1]["round_index"] if records else 0
    summary = {
        "rounds_completed_this_run": len(records),
        "total_rounds_completed": total_rounds_completed,
        "pretrainer_checkpoint": str(args.pretrainer_checkpoint),
        "planner_checkpoint": str(args.planner_checkpoint),
        "round_metrics": str(args.round_metrics),
        "effective_model_config": records[-1]["effective_model_config"] if records else None,
        "effective_learning_rates": records[-1]["effective_learning_rates"] if records else None,
        "last_round": records[-1] if records else None,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
