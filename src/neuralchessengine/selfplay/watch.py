from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import chess
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.runtime.engine_move_selector import ModelMoveSelector
from neuralchessengine.runtime.planner_checkpoint import load_recurrent_planner_checkpoint

if TYPE_CHECKING:
    from neuralchessengine.model.recurrent import RecurrentPlanner


def _coerce_device(device: torch.device | str) -> torch.device:
    return torch.device(device) if isinstance(device, str) else device


def _build_model_move_selector(
    planner: RecurrentPlanner,
    *,
    device: torch.device | str,
    max_recurrent_steps: int | None = None,
    history_len: int = 8,
) -> ModelMoveSelector:
    dev = _coerce_device(device)
    steps = planner.num_recurrent_steps if max_recurrent_steps is None else max_recurrent_steps
    if steps < 1:
        raise ValueError("max_recurrent_steps must be >= 1")
    return ModelMoveSelector(
        planner,
        device=dev,
        max_recurrent_steps=steps,
        history_len=history_len,
    )


def _canonical_checkpoint_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _display_path_parts(path: str | Path) -> tuple[str, ...]:
    normalized = _canonical_checkpoint_path(path)
    parts = list(normalized.parts)
    if normalized.anchor:
        parts = parts[1:]
    if not parts:
        return (normalized.stem or str(normalized),)
    parts[-1] = normalized.stem
    return tuple(parts)


def checkpoint_labels(paths: Sequence[str | Path]) -> list[str]:
    """Return short readable labels that distinguish different checkpoint paths."""

    canonical = [_canonical_checkpoint_path(path) for path in paths]
    display_parts = [_display_path_parts(path) for path in canonical]
    labels: list[str] = []
    for index, parts in enumerate(display_parts):
        for suffix_len in range(1, len(parts) + 1):
            label = "/".join(parts[-suffix_len:])
            conflicts = False
            for other_index, other_parts in enumerate(display_parts):
                if other_index == index or canonical[other_index] == canonical[index]:
                    continue
                other_label = "/".join(other_parts[-suffix_len:])
                if other_label == label:
                    conflicts = True
                    break
            if not conflicts:
                labels.append(label)
                break
        else:
            labels.append("/".join(parts))
    return labels


def load_model_move_selector_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str,
    max_recurrent_steps: int | None = None,
    history_len: int = 8,
) -> ModelMoveSelector:
    """Load a planner checkpoint and wrap it as a ``ModelMoveSelector``."""

    dev = _coerce_device(device)
    planner = load_recurrent_planner_checkpoint(checkpoint_path, device=dev)
    return _build_model_move_selector(
        planner,
        device=dev,
        max_recurrent_steps=max_recurrent_steps,
        history_len=history_len,
    )


def load_model_match_selectors(
    *,
    white_checkpoint: str | Path,
    black_checkpoint: str | Path,
    device: torch.device | str,
    white_max_recurrent_steps: int | None = None,
    black_max_recurrent_steps: int | None = None,
    history_len: int = 8,
) -> tuple[ModelMoveSelector, ModelMoveSelector]:
    """Load two checkpoint-backed selectors, reusing planner objects when possible."""

    dev = _coerce_device(device)
    planners_by_path: dict[Path, RecurrentPlanner] = {}

    def planner_for(checkpoint_path: str | Path) -> RecurrentPlanner:
        key = _canonical_checkpoint_path(checkpoint_path)
        planner = planners_by_path.get(key)
        if planner is None:
            planner = load_recurrent_planner_checkpoint(key, device=dev)
            planners_by_path[key] = planner
        return planner

    white_planner = planner_for(white_checkpoint)
    black_planner = planner_for(black_checkpoint)
    return (
        _build_model_move_selector(
            white_planner,
            device=dev,
            max_recurrent_steps=white_max_recurrent_steps,
            history_len=history_len,
        ),
        _build_model_move_selector(
            black_planner,
            device=dev,
            max_recurrent_steps=black_max_recurrent_steps,
            history_len=history_len,
        ),
    )


def format_move_log(history: GameHistory) -> list[str]:
    """Render one line per ply using move number, SAN, and UCI."""

    board = chess.Board(history.start_fen)
    lines: list[str] = []
    for uci in history.moves:
        move = chess.Move.from_uci(uci)
        if not board.is_legal(move):
            raise ValueError(f"illegal move {uci!r} when formatting move log")
        prefix = f"{board.fullmove_number}." if board.turn else f"{board.fullmove_number}..."
        san = board.san(move)
        lines.append(f"{prefix} {san} ({uci})")
        board.push(move)
    return lines
