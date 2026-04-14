"""Halting-gated adaptive recurrent inference."""

import types
from dataclasses import replace

import pytest
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import PlannerStep, RecurrentPlanner
from neuralchessengine.runtime.adaptive_inference import AdaptiveInferenceResult, adaptive_recurrent_inference


def test_adaptive_respects_min_steps() -> None:
    batch = build_synthetic_trace_batch(batch_size=2).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8))
    result = adaptive_recurrent_inference(
        planner,
        batch,
        min_steps=3,
        max_steps=10,
        halting_check=lambda _step, _out: True,
    )
    assert result.steps_used == 3
    assert result.halted_early


def test_adaptive_stops_before_max_when_halting_met() -> None:
    batch = build_synthetic_trace_batch(batch_size=2).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8))
    result = adaptive_recurrent_inference(
        planner,
        batch,
        min_steps=1,
        max_steps=10,
        halting_check=lambda step, _out: step >= 2,
    )
    assert result.steps_used == 2
    assert result.halted_early


def test_adaptive_uses_max_when_halting_not_met() -> None:
    batch = build_synthetic_trace_batch(batch_size=2).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8))
    result = adaptive_recurrent_inference(
        planner,
        batch,
        min_steps=1,
        max_steps=5,
        halting_check=lambda _step, _out: False,
    )
    assert result.steps_used == 5
    assert not result.halted_early


def test_adaptive_preserves_output_shapes_and_matches_fixed_forward() -> None:
    torch.manual_seed(0)
    batch = build_synthetic_trace_batch(batch_size=2).board
    k = 3
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=99))
    ref = RecurrentPlanner(ModelConfig(num_recurrent_steps=k))
    ref.load_state_dict(planner.state_dict())
    ref_out = ref(batch)

    result = adaptive_recurrent_inference(
        planner,
        batch,
        min_steps=1,
        max_steps=k,
        halting_check=lambda step, _out: step >= k,
    )
    out = result.outputs
    assert result.steps_used == k
    assert not result.halted_early

    assert out.policy_logits.shape == ref_out.policy_logits.shape
    assert out.step_policy_logits.shape == ref_out.step_policy_logits.shape
    assert out.step_halting_logits.shape == ref_out.step_halting_logits.shape
    assert out.step_rank_stability_logits.shape == ref_out.step_rank_stability_logits.shape
    assert out.step_improvement_logits.shape == ref_out.step_improvement_logits.shape
    assert out.motif_logits.shape == ref_out.motif_logits.shape
    assert out.step_motif_logits.shape == ref_out.step_motif_logits.shape
    assert torch.allclose(out.policy_logits, ref_out.policy_logits)
    assert torch.allclose(out.step_policy_logits, ref_out.step_policy_logits)
    assert torch.allclose(out.halting_logits, ref_out.halting_logits)
    assert torch.allclose(out.halting_benefit_logits, ref_out.halting_benefit_logits)
    assert torch.allclose(out.move_criticality_logits, ref_out.move_criticality_logits)
    assert torch.allclose(out.motif_logits, ref_out.motif_logits)
    assert torch.allclose(out.step_motif_logits, ref_out.step_motif_logits)


def test_default_halting_threshold_stops_early(monkeypatch: pytest.MonkeyPatch) -> None:
    batch = build_synthetic_trace_batch(batch_size=1).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8))

    step_calls = [0]
    real_forward = planner.step.forward

    def patched_forward(
        self: PlannerStep,
        latent: torch.Tensor,
        legal_move_mask: torch.Tensor,
        padding_mask: torch.Tensor,
    ):
        latent2, outputs = real_forward(latent, legal_move_mask, padding_mask)
        step_calls[0] += 1
        dev = outputs.halting_logits.device
        if step_calls[0] == 1:
            return latent2, replace(outputs, halting_logits=torch.tensor([-20.0], device=dev))
        if step_calls[0] == 2:
            return latent2, replace(outputs, halting_logits=torch.tensor([20.0], device=dev))
        return latent2, outputs

    monkeypatch.setattr(
        planner.step,
        "forward",
        types.MethodType(patched_forward, planner.step),
    )

    result = adaptive_recurrent_inference(
        planner,
        batch,
        min_steps=1,
        max_steps=10,
        halting_prob_threshold=0.5,
    )
    assert result.steps_used == 2
    assert result.halted_early


def test_default_halting_threshold_still_respects_min_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    batch = build_synthetic_trace_batch(batch_size=1).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8))

    real_forward = planner.step.forward

    def patched_forward(
        self: PlannerStep,
        latent: torch.Tensor,
        legal_move_mask: torch.Tensor,
        padding_mask: torch.Tensor,
    ):
        latent2, outputs = real_forward(latent, legal_move_mask, padding_mask)
        return latent2, replace(
            outputs,
            halting_logits=torch.tensor([20.0], device=outputs.halting_logits.device),
        )

    monkeypatch.setattr(
        planner.step,
        "forward",
        types.MethodType(patched_forward, planner.step),
    )

    result = adaptive_recurrent_inference(
        planner,
        batch,
        min_steps=3,
        max_steps=10,
        halting_prob_threshold=0.5,
    )
    assert result.steps_used == 3
    assert result.halted_early
    assert result.outputs.step_halting_logits.shape == (3, 1)


def test_adaptive_inference_result_type() -> None:
    batch = build_synthetic_trace_batch(batch_size=1).board
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=4))
    r = adaptive_recurrent_inference(
        planner, batch, min_steps=1, max_steps=2, halting_check=lambda _s, _o: False
    )
    assert isinstance(r, AdaptiveInferenceResult)
