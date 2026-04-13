from types import SimpleNamespace

import torch
import torch.nn.functional as F

from neuralchessengine.training.search_trace import masked_binary_logits_loss, search_trace_total_loss


def test_search_trace_total_loss_reports_search_sensitivity_components() -> None:
    logits = torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32)
    targets = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    legal = torch.tensor([[True, True, True]])
    supervision = torch.tensor([[True, False, True]])

    masked = masked_binary_logits_loss(logits, targets, legal, supervision)
    expected_masked = F.binary_cross_entropy_with_logits(
        torch.tensor([2.0, 0.5], dtype=torch.float32),
        torch.tensor([1.0, 1.0], dtype=torch.float32),
    )

    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        step_policy_logits=torch.tensor(
            [[[1.0, 0.0, float("-inf")]], [[2.0, 0.0, float("-inf")]]],
            dtype=torch.float32,
        ),
        rank_stability_logits=logits,
        improvement_logits=logits,
        wdl_logits=torch.tensor([[0.2, -0.1, 0.0]], dtype=torch.float32),
        move_quality_logits=torch.tensor([[0.1, 0.9]], dtype=torch.float32),
        collapse_logits=torch.tensor([[0.6, -0.6]], dtype=torch.float32),
        uncertainty=torch.tensor([0.25], dtype=torch.float32),
        halting_logits=torch.tensor([0.1], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        board=SimpleNamespace(legal_move_mask=legal),
        search_sensitivity_mask=supervision,
        policy_targets=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        step_policy_targets=torch.tensor(
            [[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]],
            dtype=torch.float32,
        ),
        rank_stability_targets=targets,
        improvement_targets=targets,
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
    )

    loss, metrics = search_trace_total_loss(outputs, batch)

    assert torch.isfinite(masked)
    assert torch.isfinite(loss)
    assert torch.allclose(masked, expected_masked)
    assert "rank_stability_loss" in metrics
    assert "improvement_loss" in metrics
