from types import SimpleNamespace

import torch
import torch.nn.functional as F

from neuralchessengine.data.trace_motifs import TACTICAL_MOTIF_DIM
from neuralchessengine.training.losses import soft_cross_entropy
from neuralchessengine.training.search_trace import branch_move_loss, search_trace_total_loss


def test_search_trace_total_loss_reports_branch_components() -> None:
    branch_logits = torch.tensor(
        [[[2.0, 0.0, -1.0], [0.5, 1.5, -2.0]]],
        dtype=torch.float32,
    )
    branch_targets = torch.tensor(
        [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        dtype=torch.float32,
    )
    branch_reply_logits = torch.tensor(
        [[[0.0, 2.0, -1.0], [1.0, 0.5, -2.0]]],
        dtype=torch.float32,
    )
    branch_reply_targets = torch.tensor(
        [[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    branch_reply_legal_masks = torch.tensor([[[True, True, False], [True, True, False]]])
    hazard_logits = torch.tensor([[0.2, -0.3]], dtype=torch.float32)
    hazard_targets = torch.tensor([[0.1, 0.6]], dtype=torch.float32)
    branch_wdl_logits = torch.tensor(
        [[[0.2, -0.1, 0.0], [0.0, 0.1, -0.2]]],
        dtype=torch.float32,
    )
    branch_wdl_targets = torch.tensor(
        [[[0.7, 0.2, 0.1], [0.2, 0.5, 0.3]]],
        dtype=torch.float32,
    )

    branch_loss = branch_move_loss(branch_logits, branch_targets)
    expected_branch_loss = torch.stack(
        [
            soft_cross_entropy(branch_logits[:, 0, :], branch_targets[:, 0, :]),
            soft_cross_entropy(branch_logits[:, 1, :], branch_targets[:, 1, :]),
        ]
    ).mean()
    expected_hazard = F.mse_loss(hazard_logits, hazard_targets)

    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        step_policy_logits=torch.tensor(
            [[[1.0, 0.0, float("-inf")]], [[2.0, 0.0, float("-inf")]]],
            dtype=torch.float32,
        ),
        rank_stability_logits=torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32),
        improvement_logits=torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32),
        branch_move_logits=branch_logits,
        branch_reply_logits=branch_reply_logits,
        branch_hazard_logits=hazard_logits,
        branch_continuation_logits=torch.tensor(
            [[[0.4, -0.2, 0.1], [0.0, 0.3, -0.1]]],
            dtype=torch.float32,
        ),
        branch_wdl_logits=branch_wdl_logits,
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
            [[[20.0, -20.0, 20.0]], [[20.0, -20.0, 20.0]]],
            dtype=torch.float32,
        ),
        step_improvement_logits=torch.tensor(
            [[[20.0, -20.0, 20.0]], [[20.0, -20.0, 20.0]]],
            dtype=torch.float32,
        ),
        step_halting_logits=torch.tensor([[0.0], [20.0]], dtype=torch.float32),
        step_halting_benefit_logits=torch.tensor([[0.0], [-20.0]], dtype=torch.float32),
        motif_logits=torch.zeros((1, TACTICAL_MOTIF_DIM), dtype=torch.float32),
    )
    batch = SimpleNamespace(
        board=SimpleNamespace(legal_move_mask=torch.tensor([[True, True, True]])),
        search_sensitivity_mask=torch.tensor([[True, False, True]]),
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
        branch_move_targets=branch_targets,
        branch_reply_targets=branch_reply_targets,
        branch_reply_legal_masks=branch_reply_legal_masks,
        branch_hazard_targets=hazard_targets,
        branch_continuation_targets=torch.tensor([[0, 1]], dtype=torch.long),
        branch_wdl_targets=branch_wdl_targets,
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
        step_halting_benefit_targets=torch.tensor([[0.0], [0.0]], dtype=torch.float32),
        motif_targets=torch.zeros((1, TACTICAL_MOTIF_DIM), dtype=torch.float32),
        motif_mask=torch.zeros((1,), dtype=torch.bool),
    )

    loss, metrics = search_trace_total_loss(outputs, batch)

    assert torch.isfinite(branch_loss)
    assert torch.isfinite(loss)
    assert torch.allclose(branch_loss, expected_branch_loss)
    assert torch.allclose(metrics["branch_move_loss"], expected_branch_loss.detach())
    assert torch.allclose(metrics["branch_hazard_loss"], expected_hazard.detach())
