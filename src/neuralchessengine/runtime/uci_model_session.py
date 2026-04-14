"""Model-backed move selection wired for the bounded UCI host."""

from __future__ import annotations

import chess
import torch

from neuralchessengine.engine.uci import BoundedMoveSelector, ComputeLimits
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.engine_move_selector import select_uci_move_with_limits


def create_model_bounded_move_selector(
    planner: RecurrentPlanner,
    device: torch.device | str,
    *,
    history_len: int = 8,
    default_steps: int = 4,
    max_recurrent_cap: int = 32,
) -> BoundedMoveSelector:
    """Return ``(board, limits) -> uci`` for :func:`~neuralchessengine.engine.uci.run_uci_session`."""

    dev = torch.device(device) if isinstance(device, str) else device

    def pick(board: chess.Board, limits: ComputeLimits) -> str:
        return select_uci_move_with_limits(
            planner,
            board,
            limits,
            device=dev,
            history_len=history_len,
            default_steps=default_steps,
            max_recurrent_cap=max_recurrent_cap,
        )

    return pick
