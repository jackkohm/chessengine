"""Research inference: recurrent steps + optional one-shot micro-planning."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.research_microplan_inference import (
    ResearchMicroplanInferenceResult,
    research_inference_with_microplan,
)


def _fixture_fens(batch_size: int = 2) -> list[str]:
    fixtures = [
        {
            "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        },
        {
            "fen": "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
        },
    ]
    return [fixtures[idx % len(fixtures)]["fen"] for idx in range(batch_size)]


def test_no_micro_trigger_runs_full_recurrent_budget() -> None:
    fens = _fixture_fens(2)
    batch = build_synthetic_trace_batch(batch_size=2).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8, num_branches=2))

    r = research_inference_with_microplan(
        planner,
        batch,
        root_fens=fens,
        min_steps_before_micro_trigger=1,
        max_recurrent_steps_before_micro=4,
        uncertainty_micro_trigger_threshold=1e9,
        post_microplan_refinement_steps=0,
    )

    assert not r.microplan_invoked
    assert r.microplan_result is None
    assert r.microplan_summary is None
    assert r.recurrent_steps_pre_micro == 4
    assert r.recurrent_steps_post_micro == 0
    assert r.total_recurrent_steps == 4
    assert r.outputs.step_policy_logits.shape[0] == 4


def test_explicit_trigger_invokes_micro_planner_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fens = _fixture_fens(2)
    batch = build_synthetic_trace_batch(batch_size=2).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8, num_branches=2))

    calls: list[int] = []

    def fake_micro(model, fens_arg, num_branches=None):
        calls.append(1)
        return SimpleNamespace(
            selected_moves=(("a2a3",),) * len(fens_arg),
            child_fens=(("child",),) * len(fens_arg),
            child_wdl_logits=torch.zeros(len(fens_arg), 1, 3),
            child_uncertainty=torch.zeros(len(fens_arg), 1),
        )

    monkeypatch.setattr(
        "neuralchessengine.runtime.research_microplan_inference.run_micro_planner",
        fake_micro,
    )

    r = research_inference_with_microplan(
        planner,
        batch,
        root_fens=fens,
        min_steps_before_micro_trigger=3,
        max_recurrent_steps_before_micro=10,
        micro_trigger=lambda step, _out: step >= 3,
        post_microplan_refinement_steps=0,
    )

    assert r.microplan_invoked
    assert sum(calls) == 1
    assert r.recurrent_steps_pre_micro == 3
    assert r.recurrent_steps_post_micro == 0
    assert r.total_recurrent_steps == 3
    assert r.microplan_result is not None
    assert r.microplan_summary is not None
    assert r.microplan_summary["num_root_positions"] == 2


def test_post_microplan_refinement_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    fens = _fixture_fens(1)
    batch = build_synthetic_trace_batch(batch_size=1).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8, num_branches=2))

    monkeypatch.setattr(
        "neuralchessengine.runtime.research_microplan_inference.run_micro_planner",
        lambda *a, **k: SimpleNamespace(
            selected_moves=(("e2e4",),),
            child_fens=(("child",),),
            child_wdl_logits=torch.zeros(1, 1, 3),
            child_uncertainty=torch.zeros(1, 1),
        ),
    )

    r = research_inference_with_microplan(
        planner,
        batch,
        root_fens=fens,
        min_steps_before_micro_trigger=1,
        max_recurrent_steps_before_micro=5,
        micro_trigger=lambda _s, _o: True,
        post_microplan_refinement_steps=2,
    )

    assert r.microplan_invoked
    assert r.recurrent_steps_pre_micro == 1
    assert r.recurrent_steps_post_micro == 2
    assert r.total_recurrent_steps == 3
    assert r.outputs.step_policy_logits.shape[0] == 3


def test_metadata_contract_and_explicit_micro_feedback() -> None:
    fens = _fixture_fens(2)
    batch = build_synthetic_trace_batch(batch_size=2).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8, num_branches=2))

    r = research_inference_with_microplan(
        planner,
        batch,
        root_fens=fens,
        min_steps_before_micro_trigger=1,
        max_recurrent_steps_before_micro=6,
        uncertainty_micro_trigger_threshold=1e9,
        post_microplan_refinement_steps=0,
    )

    assert isinstance(r, ResearchMicroplanInferenceResult)
    assert hasattr(r, "outputs")
    assert hasattr(r, "microplan_invoked")
    assert hasattr(r, "recurrent_steps_pre_micro")
    assert hasattr(r, "recurrent_steps_post_micro")
    assert hasattr(r, "total_recurrent_steps")
    assert hasattr(r, "microplan_result")
    assert hasattr(r, "microplan_summary")
    assert hasattr(r, "halted_early_pre_micro")
    assert hasattr(r, "microplan_feedback_metadata")


def test_uncertainty_threshold_triggers_micro(monkeypatch: pytest.MonkeyPatch) -> None:
    fens = _fixture_fens(1)
    batch = build_synthetic_trace_batch(batch_size=1).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8, num_branches=2))

    real_step = planner.step.forward

    def high_uncertainty_forward(self, latent, legal_move_mask, padding_mask):
        latent2, outputs = real_step(latent, legal_move_mask, padding_mask)
        return latent2, replace(outputs, uncertainty=torch.tensor([5.0], device=outputs.uncertainty.device))

    monkeypatch.setattr(
        planner.step,
        "forward",
        __import__("types").MethodType(high_uncertainty_forward, planner.step),
    )

    captured: list[str] = []

    def recording_micro(model, fens_arg, num_branches=None):
        captured.extend(fens_arg)
        return SimpleNamespace(
            selected_moves=(("e2e4",),),
            child_fens=(("child",),),
            child_wdl_logits=torch.zeros(1, 1, 3),
            child_uncertainty=torch.zeros(1, 1),
        )

    monkeypatch.setattr(
        "neuralchessengine.runtime.research_microplan_inference.run_micro_planner",
        recording_micro,
    )

    r = research_inference_with_microplan(
        planner,
        batch,
        root_fens=fens,
        min_steps_before_micro_trigger=2,
        max_recurrent_steps_before_micro=10,
        uncertainty_micro_trigger_threshold=1.0,
        micro_trigger=None,
        post_microplan_refinement_steps=0,
    )

    assert r.microplan_invoked
    assert captured == fens


def test_no_micro_path_feedback_metadata_absent() -> None:
    """Without micro-planning, no feedback is prepared for refinement."""
    fens = _fixture_fens(2)
    batch = build_synthetic_trace_batch(batch_size=2).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8, num_branches=2))

    r = research_inference_with_microplan(
        planner,
        batch,
        root_fens=fens,
        min_steps_before_micro_trigger=1,
        max_recurrent_steps_before_micro=4,
        uncertainty_micro_trigger_threshold=1e9,
        post_microplan_refinement_steps=2,
    )

    assert not r.microplan_invoked
    assert r.microplan_feedback_metadata is None


def test_micro_feedback_applied_before_refinement_and_in_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Micro-plan evidence is written into the latent before post-micro steps."""
    fens = _fixture_fens(1)
    batch = build_synthetic_trace_batch(batch_size=1).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8, num_branches=2))

    monkeypatch.setattr(
        "neuralchessengine.runtime.research_microplan_inference.run_micro_planner",
        lambda *a, **k: SimpleNamespace(
            selected_moves=(("e2e4",),),
            child_fens=(("child",),),
            child_wdl_logits=torch.zeros(1, 1, 3),
            child_uncertainty=torch.tensor([[0.7]]),
        ),
    )

    r = research_inference_with_microplan(
        planner,
        batch,
        root_fens=fens,
        min_steps_before_micro_trigger=1,
        max_recurrent_steps_before_micro=3,
        micro_trigger=lambda _s, _o: True,
        post_microplan_refinement_steps=2,
        microplan_feedback_scale=0.25,
    )

    assert r.microplan_invoked
    meta = r.microplan_feedback_metadata
    assert meta is not None
    assert meta["applied"] is True
    assert meta["scale"] == 0.25
    assert meta["refinement_steps_after_writeback"] == 2
    assert "per_batch_feedback_scalar" in meta


def test_feedback_scale_changes_post_micro_refinement_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-zero feedback must alter recurrent outputs after micro-plan vs zero scale."""
    fens = _fixture_fens(1)
    batch = build_synthetic_trace_batch(batch_size=1).board
    cfg = ModelConfig(num_recurrent_steps=8, num_branches=2)

    monkeypatch.setattr(
        "neuralchessengine.runtime.research_microplan_inference.run_micro_planner",
        lambda *a, **k: SimpleNamespace(
            selected_moves=(("e2e4",),),
            child_fens=(("child",),),
            child_wdl_logits=torch.zeros(1, 1, 3),
            child_uncertainty=torch.tensor([[1.5]]),
        ),
    )

    p0 = RecurrentPlanner(cfg)
    p1 = RecurrentPlanner(cfg)
    p1.load_state_dict(p0.state_dict())
    r0 = research_inference_with_microplan(
        p0,
        batch,
        root_fens=fens,
        min_steps_before_micro_trigger=1,
        max_recurrent_steps_before_micro=2,
        micro_trigger=lambda _s, _o: True,
        post_microplan_refinement_steps=2,
        microplan_feedback_scale=0.0,
    )
    r1 = research_inference_with_microplan(
        p1,
        batch,
        root_fens=fens,
        min_steps_before_micro_trigger=1,
        max_recurrent_steps_before_micro=2,
        micro_trigger=lambda _s, _o: True,
        post_microplan_refinement_steps=2,
        microplan_feedback_scale=3.0,
    )

    assert r0.microplan_feedback_metadata is not None
    assert r0.microplan_feedback_metadata["applied"] is False
    assert r1.microplan_feedback_metadata is not None
    assert r1.microplan_feedback_metadata["applied"] is True

    torch.testing.assert_close(
        r0.outputs.step_policy_logits[0],
        r1.outputs.step_policy_logits[0],
    )
    assert not torch.allclose(
        r0.outputs.step_policy_logits[-1],
        r1.outputs.step_policy_logits[-1],
    )


def test_halting_exits_before_micro(monkeypatch: pytest.MonkeyPatch) -> None:
    fens = _fixture_fens(1)
    batch = build_synthetic_trace_batch(batch_size=1).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8, num_branches=2))

    calls: list[int] = []

    def fail_if_micro(*a, **k):
        calls.append(1)
        raise AssertionError("micro should not run")

    monkeypatch.setattr(
        "neuralchessengine.runtime.research_microplan_inference.run_micro_planner",
        fail_if_micro,
    )

    r = research_inference_with_microplan(
        planner,
        batch,
        root_fens=fens,
        min_steps_before_halting=1,
        min_steps_before_micro_trigger=3,
        max_recurrent_steps_before_micro=10,
        halting_check=lambda step, _o: step >= 2,
        uncertainty_micro_trigger_threshold=-1.0,
        post_microplan_refinement_steps=0,
    )

    assert not r.microplan_invoked
    assert r.recurrent_steps_pre_micro == 2
    assert calls == []
