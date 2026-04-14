"""Per-step recurrent supervision for halting, rank stability, and improvement."""

from types import SimpleNamespace

import pytest
import torch

from neuralchessengine.data.trace_motifs import TACTICAL_MOTIF_DIM
from neuralchessengine.training.losses import soft_cross_entropy
from neuralchessengine.training.search_trace import recurrent_policy_loss, search_trace_total_loss


def test_recurrent_policy_loss_ignores_masked_padded_steps() -> None:
    step_policy_logits = torch.tensor(
        [
            [[8.0, -8.0, -8.0], [8.0, -8.0, -8.0]],
            [[-8.0, 8.0, -8.0], [-8.0, -8.0, 8.0]],
            [[-8.0, -8.0, 8.0], [-8.0, 8.0, -8.0]],
        ],
        dtype=torch.float32,
    )
    step_policy_targets = torch.tensor(
        [
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    step_policy_mask = torch.tensor(
        [
            [True, True],
            [True, False],
            [True, False],
        ],
        dtype=torch.bool,
    )

    loss = recurrent_policy_loss(step_policy_logits, step_policy_targets, step_policy_mask)
    expected = torch.stack(
        [
            soft_cross_entropy(step_policy_logits[0], step_policy_targets[0]),
            soft_cross_entropy(step_policy_logits[1, :1], step_policy_targets[1, :1]),
        ]
    ).mean()

    assert torch.allclose(loss, expected)


def test_search_trace_total_loss_includes_step_recurrent_metrics() -> None:
    logits = torch.tensor([[20.0, -20.0, 20.0]], dtype=torch.float32)
    targets = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    legal = torch.tensor([[True, False, True]])
    s, b, v = 3, 1, 3
    step_rank = torch.tensor(
        [[[20.0, -20.0, 20.0]], [[20.0, -20.0, 20.0]], [[20.0, -20.0, 20.0]]],
        dtype=torch.float32,
    )
    step_imp = torch.tensor(
        [[[20.0, -20.0, 20.0]], [[20.0, -20.0, 20.0]], [[20.0, -20.0, 20.0]]],
        dtype=torch.float32,
    )
    step_halt_logits = torch.tensor([[0.0], [20.0], [-20.0]], dtype=torch.float32)
    step_halt_targets = torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float32)
    step_halt_mask = torch.tensor([[False], [True], [True]], dtype=torch.bool)
    step_sens = torch.ones(s, b, v, dtype=torch.bool) & legal.unsqueeze(0).expand(s, -1, -1)
    step_targets = targets.unsqueeze(0).expand(s, -1, -1)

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
        step_rank_stability_logits=step_rank,
        step_improvement_logits=step_imp,
        step_halting_logits=step_halt_logits,
        branch_move_logits=torch.tensor([[[2.0, 0.0, -1.0], [0.5, 1.5, -2.0]]], dtype=torch.float32),
        branch_reply_logits=torch.tensor([[[0.0, 2.0, -1.0], [1.0, 0.5, -2.0]]], dtype=torch.float32),
        branch_hazard_logits=torch.tensor([[0.2, -0.3]], dtype=torch.float32),
        branch_continuation_logits=torch.tensor([[[0.4, -0.2, 0.1], [0.0, 0.3, -0.1]]], dtype=torch.float32),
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
        step_halting_benefit_logits=torch.tensor([[0.0], [-20.0], [-20.0]], dtype=torch.float32),
        motif_logits=torch.zeros((1, TACTICAL_MOTIF_DIM), dtype=torch.float32),
    )
    batch = SimpleNamespace(
        board=SimpleNamespace(legal_move_mask=legal),
        search_sensitivity_mask=legal,
        step_search_sensitivity_mask=step_sens,
        step_halting_targets=step_halt_targets,
        step_halting_mask=step_halt_mask,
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
        step_rank_stability_targets=step_targets,
        step_improvement_targets=step_targets,
        branch_move_targets=torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float32),
        branch_reply_targets=torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float32),
        branch_reply_legal_masks=torch.tensor([[[True, True, False], [True, True, False]]]),
        branch_hazard_targets=torch.tensor([[0.1, 0.6]], dtype=torch.float32),
        branch_continuation_targets=torch.tensor([[0, 1]], dtype=torch.long),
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
        move_criticality_targets=torch.tensor([0.0], dtype=torch.float32),
        step_halting_benefit_targets=torch.tensor([[0.0], [0.0], [0.0]], dtype=torch.float32),
        motif_targets=torch.zeros((1, TACTICAL_MOTIF_DIM), dtype=torch.float32),
        motif_mask=torch.zeros((1,), dtype=torch.bool),
    )

    loss, metrics = search_trace_total_loss(outputs, batch)

    assert "step_halting_loss" in metrics
    assert "step_rank_stability_loss" in metrics
    assert "step_improvement_loss" in metrics
    assert torch.isfinite(loss)
    assert metrics["step_halting_loss"].item() == pytest.approx(0.0, abs=1e-4)
    assert metrics["step_rank_stability_loss"].item() == pytest.approx(0.0, abs=1e-4)
    assert metrics["step_improvement_loss"].item() == pytest.approx(0.0, abs=1e-4)

    component_sum = (
        metrics["policy_loss"]
        + metrics["step_policy_loss"]
        + metrics["rank_stability_loss"]
        + metrics["improvement_loss"]
        + metrics["step_rank_stability_loss"]
        + metrics["step_improvement_loss"]
        + metrics["step_halting_loss"]
        + metrics["halting_benefit_loss"]
        + metrics["move_criticality_loss"]
        + metrics["step_halting_benefit_loss"]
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
        + metrics["motif_loss"]
    )
    assert torch.allclose(loss.detach(), component_sum)
