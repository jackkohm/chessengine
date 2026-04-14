"""Shared optional export of :class:`~neuralchessengine.model.recurrent.RecurrentPlanner` after smoke loops."""

from __future__ import annotations

from pathlib import Path

from neuralchessengine.config import ModelConfig
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.planner_checkpoint import save_recurrent_planner_checkpoint


def save_recurrent_planner_checkpoint_if_requested(
    planner: RecurrentPlanner,
    *,
    model_config: ModelConfig,
    planner_checkpoint_path: str | Path | None,
) -> None:
    if planner_checkpoint_path is None:
        return
    save_recurrent_planner_checkpoint(
        planner, planner_checkpoint_path, model_config=model_config
    )
