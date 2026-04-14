"""Evaluate a recurrent planner checkpoint on a Lichess-style puzzle CSV (first-move top-1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.data.puzzle_corpus import PuzzleSource
from neuralchessengine.eval.puzzle_first_move import evaluate_puzzle_csv_first_move_top1


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Load a planner checkpoint and score first-move top-1 accuracy on a puzzle CSV. "
            "Metric: greedy legal-masked policy argmax at start FEN vs first solution UCI "
            "(see neuralchessengine.eval.puzzle_first_move.PUZZLE_FIRST_MOVE_TOP1_METRIC)."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Planner checkpoint (.pt)")
    parser.add_argument("--puzzle-csv", type=Path, required=True, help="Puzzle corpus CSV path")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help='Torch device for checkpoint load and inference (e.g. "cpu", "cuda:0")',
    )
    parser.add_argument(
        "--max-recurrent-steps",
        type=int,
        default=None,
        help="Override planner recurrent steps (default: checkpoint metadata)",
    )
    parser.add_argument(
        "--history-len",
        type=int,
        default=8,
        help="Board history length passed to the encoder (default: 8)",
    )
    parser.add_argument(
        "--source",
        choices=[s.value for s in PuzzleSource],
        default=None,
        help="Optional puzzle source override for load_puzzle_corpus",
    )
    parser.add_argument("--json", action="store_true", help="Print a single JSON object (RFC-safe floats)")
    args = parser.parse_args()

    summary = evaluate_puzzle_csv_first_move_top1(
        puzzle_csv_path=str(args.puzzle_csv),
        checkpoint_path=str(args.checkpoint),
        device=args.device,
        max_recurrent_steps=args.max_recurrent_steps,
        history_len=args.history_len,
        source=args.source,
    )

    if args.json:
        payload = summary.to_json_dict()
        payload["checkpoint"] = str(args.checkpoint)
        payload["puzzle_csv"] = str(args.puzzle_csv)
        payload["device"] = args.device
        print(json.dumps(payload, sort_keys=True))
        return

    acc_display = "nan" if summary.num_puzzles == 0 else f"{summary.accuracy:.4f}"
    print(summary.metric)
    print(
        f"  puzzles={summary.num_puzzles} rejected={summary.num_rejected} "
        f"correct={summary.num_correct} accuracy={acc_display}"
    )
    print(f"  checkpoint={args.checkpoint}")
    print(f"  puzzle_csv={args.puzzle_csv}")
    print(f"  device={args.device}")


if __name__ == "__main__":
    main()
