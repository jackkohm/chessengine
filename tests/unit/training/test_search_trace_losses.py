from neuralchessengine.training.losses import soft_cross_entropy
from types import SimpleNamespace

import pytest
import torch

from neuralchessengine.data.trace_motifs import TACTICAL_MOTIF_DIM
from neuralchessengine.training.search_trace import recurrent_policy_loss, search_trace_total_loss


def test_search_trace_total_loss_is_finite_and_reports_component_sum() -> None:
    logits = torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32)
    targets = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    legal = torch.tensor([[True, False, True]])
    branch_logits = torch.tensor(
        [[[2.0, 0.0, -1.0], [0.5, 1.5, -2.0]]],
        dtype=torch.float32,
    )
    branch_targets = torch.tensor(
        [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        dtype=torch.float32,
    )
    branch_hazards = torch.tensor([[0.2, -0.3]], dtype=torch.float32)
    branch_hazard_targets = torch.tensor([[0.1, 0.6]], dtype=torch.float32)

    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        step_policy_logits=torch.tensor(
            [
                [[1.0, 0.0, float("-inf")]],
                [[2.0, 0.0, float("-inf")]],
                [[3.0, 0.0, float("-inf")]],
            ],
            dtype=torch.float32,
        ),
        rank_stability_logits=logits,
        improvement_logits=logits,
        branch_move_logits=branch_logits,
        branch_reply_logits=torch.tensor(
            [[[0.0, 2.0, -1.0], [1.0, 0.5, -2.0]]],
            dtype=torch.float32,
        ),
        branch_hazard_logits=branch_hazards,
        branch_continuation_logits=torch.tensor(
            [[[0.4, -0.2, 0.1], [0.0, 0.3, -0.1]]],
            dtype=torch.float32,
        ),
        branch_wdl_logits=torch.tensor(
            [[[0.2, -0.1, 0.0], [0.0, 0.1, -0.2]]],
            dtype=torch.float32,
        ),
        branch_diversity=torch.tensor([[0.25, 0.75]], dtype=torch.float32),
        branch_uncertainty=torch.tensor([[0.4, 0.7]], dtype=torch.float32),
        wdl_logits=torch.tensor([[0.2, -0.1, 0.0]], dtype=torch.float32),
        mate_distance_logits=torch.tensor([[0.4, -0.1, 0.0, 0.2, -0.3, 0.1]], dtype=torch.float32),
        conversion_logits=torch.tensor([[0.2, 0.1, -0.4, 0.0]], dtype=torch.float32),
        move_quality_logits=torch.tensor([[0.1, 0.9]], dtype=torch.float32),
        collapse_logits=torch.tensor([[0.6, -0.6]], dtype=torch.float32),
        uncertainty=torch.tensor([0.25], dtype=torch.float32),
        halting_logits=torch.tensor([0.1], dtype=torch.float32),
        halting_benefit_logits=torch.tensor([-20.0], dtype=torch.float32),
        move_criticality_logits=torch.tensor([-20.0], dtype=torch.float32),
        step_rank_stability_logits=torch.tensor(
            [
                [[20.0, -20.0, 20.0]],
                [[20.0, -20.0, 20.0]],
                [[20.0, -20.0, 20.0]],
            ],
            dtype=torch.float32,
        ),
        step_improvement_logits=torch.tensor(
            [
                [[20.0, -20.0, 20.0]],
                [[20.0, -20.0, 20.0]],
                [[20.0, -20.0, 20.0]],
            ],
            dtype=torch.float32,
        ),
        step_halting_logits=torch.tensor([[0.0], [20.0], [-20.0]], dtype=torch.float32),
        step_halting_benefit_logits=torch.tensor([[0.0], [-20.0], [-20.0]], dtype=torch.float32),
        motif_logits=torch.zeros((1, TACTICAL_MOTIF_DIM), dtype=torch.float32),
    )
    batch = SimpleNamespace(
        board=SimpleNamespace(legal_move_mask=legal),
        search_sensitivity_mask=legal,
        step_search_sensitivity_mask=torch.tensor(
            [
                [[True, False, True]],
                [[True, False, True]],
                [[True, False, True]],
            ]
        ),
        policy_targets=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        step_policy_targets=torch.tensor(
            [
                [[1.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0]],
            ],
            dtype=torch.float32,
        ),
        rank_stability_targets=targets,
        improvement_targets=targets,
        step_rank_stability_targets=targets.unsqueeze(0).expand(3, -1, -1),
        step_improvement_targets=targets.unsqueeze(0).expand(3, -1, -1),
        step_halting_targets=torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float32),
        step_halting_mask=torch.tensor([[False], [True], [True]], dtype=torch.bool),
        branch_move_targets=branch_targets,
        branch_reply_targets=torch.tensor(
            [[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]],
            dtype=torch.float32,
        ),
        branch_reply_legal_masks=torch.tensor([[[True, True, False], [True, True, False]]]),
        branch_hazard_targets=branch_hazard_targets,
        branch_continuation_targets=torch.tensor([[0, 1]], dtype=torch.long),
        branch_wdl_targets=torch.tensor(
            [[[0.7, 0.2, 0.1], [0.2, 0.5, 0.3]]],
            dtype=torch.float32,
        ),
        branch_diversity_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        branch_uncertainty_targets=torch.tensor([[0.90, 0.93]], dtype=torch.float32),
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        mate_distance_targets=torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        conversion_targets=torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
        halting_benefit_targets=torch.tensor([0.0], dtype=torch.float32),
        move_criticality_targets=torch.tensor([0.5], dtype=torch.float32),
        step_halting_benefit_targets=torch.tensor([[0.0], [0.0], [0.0]], dtype=torch.float32),
        motif_targets=torch.zeros((1, TACTICAL_MOTIF_DIM), dtype=torch.float32),
        motif_mask=torch.zeros((1,), dtype=torch.bool),
    )

    step_policy = recurrent_policy_loss(outputs.step_policy_logits, batch.step_policy_targets)
    loss, metrics = search_trace_total_loss(outputs, batch)
    expected_step_policy = torch.stack(
        [
            soft_cross_entropy(outputs.step_policy_logits[0], batch.step_policy_targets[0]),
            soft_cross_entropy(outputs.step_policy_logits[1], batch.step_policy_targets[1]),
        ]
    ).mean()

    component_sum = (
        metrics["policy_loss"]
        + metrics["step_policy_loss"]
        + metrics["rank_stability_loss"]
        + metrics["improvement_loss"]
        + metrics["step_rank_stability_loss"]
        + metrics["step_improvement_loss"]
        + metrics["step_halting_loss"]
        + metrics["branch_move_loss"]
        + metrics["branch_reply_loss"]
        + metrics["branch_hazard_loss"]
        + metrics["branch_continuation_loss"]
        + metrics["branch_wdl_loss"]
        + metrics["branch_diversity_loss"]
        + metrics["branch_uncertainty_loss"]
        + metrics["wdl_loss"]
        + metrics["mate_distance_loss"]
        + metrics["conversion_loss"]
        + metrics["move_quality_loss"]
        + metrics["collapse_loss"]
        + metrics["uncertainty_loss"]
        + metrics["halting_loss"]
        + metrics["halting_benefit_loss"]
        + metrics["move_criticality_loss"]
        + metrics["step_halting_benefit_loss"]
        + metrics["motif_loss"]
    )

    assert torch.isfinite(step_policy)
    assert torch.isfinite(loss)
    assert torch.allclose(step_policy, expected_step_policy)
    assert torch.allclose(loss.detach(), component_sum)
    assert torch.allclose(metrics["loss"], component_sum)
    assert "move_criticality_loss" in metrics
    assert metrics["mean_move_criticality_target"].item() == pytest.approx(0.5, abs=1e-5)


def test_search_trace_total_loss_rejects_branch_continuation_bucket_mismatch() -> None:
    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        step_policy_logits=torch.tensor([[[1.0, 0.0, float("-inf")]], [[2.0, 0.0, float("-inf")]]], dtype=torch.float32),
        rank_stability_logits=torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32),
        improvement_logits=torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32),
        branch_move_logits=torch.tensor([[[2.0, 0.0, -1.0], [0.5, 1.5, -2.0]]], dtype=torch.float32),
        branch_reply_logits=torch.tensor([[[0.0, 2.0, -1.0], [1.0, 0.5, -2.0]]], dtype=torch.float32),
        branch_hazard_logits=torch.tensor([[0.2, -0.3]], dtype=torch.float32),
        branch_continuation_logits=torch.tensor(
            [[[0.4, -0.2, 0.1], [0.0, 0.3, -0.1]]],
            dtype=torch.float32,
        ),
        branch_wdl_logits=torch.tensor([[[0.2, -0.1, 0.0], [0.0, 0.1, -0.2]]], dtype=torch.float32),
        branch_diversity=torch.tensor([[0.25, 0.75]], dtype=torch.float32),
        branch_uncertainty=torch.tensor([[0.4, 0.7]], dtype=torch.float32),
        wdl_logits=torch.tensor([[0.2, -0.1, 0.0]], dtype=torch.float32),
        mate_distance_logits=torch.tensor([[0.4, -0.1, 0.0, 0.2, -0.3, 0.1]], dtype=torch.float32),
        conversion_logits=torch.tensor([[0.2, 0.1, -0.4, 0.0]], dtype=torch.float32),
        move_quality_logits=torch.tensor([[0.1, 0.9]], dtype=torch.float32),
        collapse_logits=torch.tensor([[0.6, -0.6]], dtype=torch.float32),
        uncertainty=torch.tensor([0.25], dtype=torch.float32),
        halting_logits=torch.tensor([0.1], dtype=torch.float32),
        halting_benefit_logits=torch.tensor([-20.0], dtype=torch.float32),
        move_criticality_logits=torch.tensor([-20.0], dtype=torch.float32),
        step_rank_stability_logits=torch.tensor(
            [
                [[20.0, -20.0, 20.0]],
                [[20.0, -20.0, 20.0]],
            ],
            dtype=torch.float32,
        ),
        step_improvement_logits=torch.tensor(
            [
                [[20.0, -20.0, 20.0]],
                [[20.0, -20.0, 20.0]],
            ],
            dtype=torch.float32,
        ),
        step_halting_logits=torch.tensor([[0.0], [20.0]], dtype=torch.float32),
        step_halting_benefit_logits=torch.tensor([[0.0], [-20.0]], dtype=torch.float32),
        motif_logits=torch.zeros((1, TACTICAL_MOTIF_DIM), dtype=torch.float32),
    )
    batch = SimpleNamespace(
        board=SimpleNamespace(legal_move_mask=torch.tensor([[True, False, True]])),
        search_sensitivity_mask=torch.tensor([[True, False, True]]),
        step_search_sensitivity_mask=torch.tensor(
            [[[True, False, True]], [[True, False, True]]],
        ),
        policy_targets=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        step_policy_targets=torch.tensor([[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]], dtype=torch.float32),
        rank_stability_targets=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32),
        improvement_targets=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32),
        step_rank_stability_targets=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32).unsqueeze(0).expand(2, -1, -1),
        step_improvement_targets=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32).unsqueeze(0).expand(2, -1, -1),
        step_halting_targets=torch.tensor([[0.0], [1.0]], dtype=torch.float32),
        step_halting_mask=torch.tensor([[False], [True]], dtype=torch.bool),
        branch_move_targets=torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float32),
        branch_reply_targets=torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float32),
        branch_reply_legal_masks=torch.tensor([[[True, True, False], [True, True, False]]]),
        branch_hazard_targets=torch.tensor([[0.1, 0.6]], dtype=torch.float32),
        branch_continuation_targets=torch.tensor([[0, 1]], dtype=torch.long),
        branch_continuation_bucket_count=4,
        branch_wdl_targets=torch.tensor([[[0.7, 0.2, 0.1], [0.2, 0.5, 0.3]]], dtype=torch.float32),
        branch_diversity_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        branch_uncertainty_targets=torch.tensor([[0.90, 0.93]], dtype=torch.float32),
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        mate_distance_targets=torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        conversion_targets=torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
        halting_benefit_targets=torch.tensor([0.0], dtype=torch.float32),
        move_criticality_targets=torch.tensor([0.5], dtype=torch.float32),
        step_halting_benefit_targets=torch.tensor([[0.0], [0.0]], dtype=torch.float32),
        motif_targets=torch.zeros((1, TACTICAL_MOTIF_DIM), dtype=torch.float32),
        motif_mask=torch.zeros((1,), dtype=torch.bool),
    )

    with pytest.raises(ValueError, match="branch continuation bucket count"):
        search_trace_total_loss(outputs, batch)
