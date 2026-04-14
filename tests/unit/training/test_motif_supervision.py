"""Motif multi-label supervision on trace batches (masked BCE, metrics)."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from neuralchessengine.data.trace_motifs import TACTICAL_MOTIF_DIM
from neuralchessengine.training.search_trace import motif_supervision_loss, search_trace_total_loss


def test_motif_supervision_loss_ignores_masked_rows() -> None:
    d = TACTICAL_MOTIF_DIM
    logits = torch.tensor(
        [
            [2.0] + [0.0] * (d - 1),
            [0.0] * d,
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor(
        [
            [1.0] + [0.0] * (d - 1),
            [1.0, 0.0] + [0.0] * (d - 2),
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor([True, False], dtype=torch.bool)
    expected = F.binary_cross_entropy_with_logits(logits[:1], targets[:1])
    got = motif_supervision_loss(logits, targets, mask)
    assert torch.allclose(got, expected)


def test_motif_supervision_loss_zero_when_no_supervised_rows() -> None:
    d = TACTICAL_MOTIF_DIM
    logits = torch.randn(2, d, requires_grad=True)
    targets = torch.zeros(2, d)
    mask = torch.zeros(2, dtype=torch.bool)
    loss = motif_supervision_loss(logits, targets, mask)
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.allclose(logits.grad, torch.zeros_like(logits))


def test_search_trace_total_loss_includes_motif_metric_when_masked() -> None:
    """With motif_mask True, motif_loss is nonzero and appears in metrics; additive to total."""
    d = TACTICAL_MOTIF_DIM
    legal = torch.tensor([[True, False, True]])
    logits = torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32)
    motif_logits = torch.tensor([[3.0] + [0.0] * (d - 1)], dtype=torch.float32)
    motif_targets = torch.tensor([[1.0] + [0.0] * (d - 1)], dtype=torch.float32)

    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        step_policy_logits=torch.tensor(
            [
                [[1.0, 0.0, float("-inf")]],
                [[2.0, 0.0, float("-inf")]],
            ],
            dtype=torch.float32,
        ),
        rank_stability_logits=logits,
        improvement_logits=logits,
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
        motif_logits=motif_logits,
        step_rank_stability_logits=torch.tensor(
            [[[20.0, -20.0, 20.0]], [[20.0, -20.0, 20.0]]],
            dtype=torch.float32,
        ),
        step_improvement_logits=torch.tensor(
            [[[20.0, -20.0, 20.0]], [[20.0, -20.0, 20.0]]],
            dtype=torch.float32,
        ),
        step_halting_logits=torch.tensor([[0.0], [20.0]], dtype=torch.float32),
        step_halting_benefit_logits=torch.tensor([[0.0], [-20.0]], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        board=SimpleNamespace(legal_move_mask=legal),
        search_sensitivity_mask=legal,
        step_search_sensitivity_mask=torch.tensor(
            [[[True, False, True]], [[True, False, True]]],
        ),
        policy_targets=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        step_policy_targets=torch.tensor(
            [[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]],
            dtype=torch.float32,
        ),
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
        motif_targets=motif_targets,
        motif_mask=torch.tensor([True], dtype=torch.bool),
    )

    loss, metrics = search_trace_total_loss(outputs, batch)
    expected_motif = motif_supervision_loss(motif_logits, motif_targets, batch.motif_mask)
    assert "motif_loss" in metrics
    assert torch.allclose(metrics["motif_loss"], expected_motif.detach())
    assert metrics["motif_loss"].item() > 0
    assert torch.isfinite(loss)
