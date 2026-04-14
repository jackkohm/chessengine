"""Model-backed UCI path: compute limits must change recurrent inference settings."""

from __future__ import annotations

import io
from typing import Any

import chess
import pytest
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.engine.uci import ComputeLimits, run_uci_session
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime import engine_move_selector as ems_mod
from neuralchessengine.runtime.engine_move_selector import select_uci_move_with_limits
from neuralchessengine.runtime.uci_model_session import create_model_bounded_move_selector

_REAL_INFER = ems_mod.run_single_position_inference


def test_select_uci_move_with_limits_threads_max_steps_to_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_run(planner, batch, **kwargs):
        captured.append(kwargs)
        return _REAL_INFER(planner, batch, **kwargs)

    monkeypatch.setattr(ems_mod, "run_single_position_inference", fake_run)

    torch.manual_seed(0)
    board = chess.Board()
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8))
    shallow = ComputeLimits(depth=2)
    deep = ComputeLimits(depth=6)

    select_uci_move_with_limits(
        planner,
        board,
        shallow,
        device=torch.device("cpu"),
        default_steps=4,
        max_recurrent_cap=32,
    )
    select_uci_move_with_limits(
        planner,
        board,
        deep,
        device=torch.device("cpu"),
        default_steps=4,
        max_recurrent_cap=32,
    )

    assert captured[0]["max_recurrent_steps"] == 2
    assert captured[1]["max_recurrent_steps"] == 6


def test_run_uci_session_model_selector_receives_parsed_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_run(planner, batch, **kwargs):
        captured.append(kwargs)
        return _REAL_INFER(planner, batch, **kwargs)

    monkeypatch.setattr(ems_mod, "run_single_position_inference", fake_run)

    torch.manual_seed(0)
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8))
    pick = create_model_bounded_move_selector(
        planner,
        torch.device("cpu"),
        default_steps=3,
        max_recurrent_cap=32,
    )
    stdin = io.StringIO("position startpos\ngo depth 5\nquit\n")
    stdout = io.StringIO()
    run_uci_session(stdin, stdout, select_move=pick)

    assert "bestmove" in stdout.getvalue()
    assert captured
    assert captured[-1]["max_recurrent_steps"] == 5


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"use_research_microplan": True}, "explicit research overrides"),
        ({"post_microplan_refinement_steps": 2}, "explicit research overrides"),
    ],
)
def test_infer_uci_move_with_limits_rejects_explicit_research_overrides(
    kwargs: dict[str, Any],
    match: str,
) -> None:
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=4))
    with pytest.raises(ValueError, match=match):
        ems_mod.infer_uci_move(
            planner,
            chess.STARTING_FEN,
            device=torch.device("cpu"),
            limits=ComputeLimits(depth=2),
            **kwargs,
        )
