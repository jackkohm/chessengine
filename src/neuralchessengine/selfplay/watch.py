from __future__ import annotations

from pathlib import Path

import chess
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.runtime.engine_move_selector import ModelMoveSelector
from neuralchessengine.runtime.planner_checkpoint import load_recurrent_planner_checkpoint


def load_model_move_selector_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str,
    max_recurrent_steps: int | None = None,
    history_len: int = 8,
) -> ModelMoveSelector:
    """Load a planner checkpoint and wrap it as a ``ModelMoveSelector``."""

    dev = torch.device(device) if isinstance(device, str) else device
    planner = load_recurrent_planner_checkpoint(checkpoint_path, device=dev)
    steps = planner.num_recurrent_steps if max_recurrent_steps is None else max_recurrent_steps
    if steps < 1:
        raise ValueError("max_recurrent_steps must be >= 1")
    return ModelMoveSelector(
        planner,
        device=dev,
        max_recurrent_steps=steps,
        history_len=history_len,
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
