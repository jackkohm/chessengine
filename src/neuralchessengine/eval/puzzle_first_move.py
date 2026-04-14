"""Bounded puzzle evaluation: greedy top-1 move at puzzle start vs first solution ply."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from neuralchessengine.data.puzzle_corpus import PuzzleCorpusRecord, PuzzleSource
from neuralchessengine.runtime.engine_move_selector import infer_uci_move
from neuralchessengine.runtime.planner_checkpoint import load_recurrent_planner_checkpoint

PUZZLE_FIRST_MOVE_TOP1_METRIC = (
    "first_move_top1: greedy legal-masked policy argmax at the puzzle CSV start FEN "
    "compared to the first UCI token in the Moves solution line (subsequent plies ignored)"
)


@dataclass(frozen=True)
class PuzzleFirstMoveEvalSummary:
    """Result of :func:`evaluate_puzzle_first_move_top1`."""

    metric: str
    num_puzzles: int
    num_correct: int
    accuracy: float
    num_rejected: int = 0

    def to_json_dict(self) -> dict[str, float | int | str | None]:
        return {
            "metric": self.metric,
            "num_puzzles": self.num_puzzles,
            "num_rejected": self.num_rejected,
            "num_correct": self.num_correct,
            "accuracy": None if math.isnan(self.accuracy) else self.accuracy,
        }


def evaluate_puzzle_first_move_top1(
    puzzles: Sequence[PuzzleCorpusRecord],
    *,
    predict_uci: Callable[[str], str],
) -> PuzzleFirstMoveEvalSummary:
    """Score each puzzle by whether ``predict_uci(start_fen)`` equals ``solution_moves[0]``."""
    correct = 0
    n = len(puzzles)
    for record in puzzles:
        expected = record.solution_moves[0]
        if predict_uci(record.start_fen) == expected:
            correct += 1
    acc = float("nan") if n == 0 else correct / n
    return PuzzleFirstMoveEvalSummary(
        metric=PUZZLE_FIRST_MOVE_TOP1_METRIC,
        num_puzzles=n,
        num_correct=correct,
        accuracy=acc,
    )


def evaluate_puzzle_csv_first_move_top1(
    *,
    puzzle_csv_path: str,
    checkpoint_path: str,
    device: torch.device | str,
    max_recurrent_steps: int | None = None,
    history_len: int = 8,
    source: PuzzleSource | str | None = None,
) -> PuzzleFirstMoveEvalSummary:
    """Load corpus + planner checkpoint and run :func:`evaluate_puzzle_first_move_top1`."""
    from neuralchessengine.data.puzzle_corpus import load_puzzle_corpus

    load_result = load_puzzle_corpus(Path(puzzle_csv_path), source=source)
    dev = torch.device(device) if isinstance(device, str) else device
    planner = load_recurrent_planner_checkpoint(checkpoint_path, device=dev)
    steps = planner.num_recurrent_steps if max_recurrent_steps is None else max_recurrent_steps

    def predict_uci(fen: str) -> str:
        return infer_uci_move(
            planner,
            fen,
            device=dev,
            max_recurrent_steps=steps,
            history_len=history_len,
        )

    summary = evaluate_puzzle_first_move_top1(load_result.puzzles, predict_uci=predict_uci)
    return replace(summary, num_rejected=len(load_result.rejected))
