from types import SimpleNamespace

import torch

from neuralchessengine.data.trace_motifs import TACTICAL_MOTIF_DIM
from neuralchessengine.training.losses import total_loss
from neuralchessengine.training.search_trace import search_trace_total_loss


def test_total_loss_and_search_trace_loss_report_extended_value_components() -> None:
    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        wdl_logits=torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float32),
        mate_distance_logits=torch.tensor([[0.4, -0.1, 0.0, 0.2, -0.3, 0.1]], dtype=torch.float32),
        conversion_logits=torch.tensor([[0.2, 0.1, -0.4, 0.0]], dtype=torch.float32),
        move_quality_logits=torch.tensor([[0.1, 0.2]], dtype=torch.float32),
        collapse_logits=torch.tensor([[0.5, -0.4]], dtype=torch.float32),
        uncertainty=torch.tensor([0.25], dtype=torch.float32),
        halting_logits=torch.tensor([0.15], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        policy_targets=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        top_n_policy_indices=torch.tensor([[0, 1, 2]], dtype=torch.long),
        top_n_policy_mask=torch.tensor([[True, True, True]]),
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        mate_distance_targets=torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        conversion_targets=torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
    )

    _, train_metrics = total_loss(outputs, batch)
    _, trace_metrics = search_trace_total_loss(
        SimpleNamespace(
            **outputs.__dict__,
            rank_stability_logits=torch.tensor([[1.0, -1.0, 0.5]], dtype=torch.float32),
            improvement_logits=torch.tensor([[1.0, -1.0, 0.5]], dtype=torch.float32),
            branch_move_logits=torch.tensor(
                [[[2.0, 0.0, -1.0], [0.5, 1.5, -2.0]]],
                dtype=torch.float32,
            ),
            branch_reply_logits=torch.tensor(
                [[[0.0, 2.0, -1.0], [1.0, 0.5, -2.0]]],
                dtype=torch.float32,
            ),
            branch_hazard_logits=torch.tensor([[0.2, -0.3]], dtype=torch.float32),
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
            step_policy_logits=torch.tensor(
                [[[1.0, 0.0, float("-inf")]], [[2.0, 0.0, float("-inf")]]],
                dtype=torch.float32,
            ),
            step_rank_stability_logits=torch.tensor(
                [[[20.0, -20.0, 20.0]], [[20.0, -20.0, 20.0]]],
                dtype=torch.float32,
            ),
            step_improvement_logits=torch.tensor(
                [[[20.0, -20.0, 20.0]], [[20.0, -20.0, 20.0]]],
                dtype=torch.float32,
            ),
            step_halting_logits=torch.tensor([[0.0], [20.0]], dtype=torch.float32),
            halting_benefit_logits=torch.tensor([-20.0], dtype=torch.float32),
            move_criticality_logits=torch.tensor([-20.0], dtype=torch.float32),
            step_halting_benefit_logits=torch.tensor([[0.0], [-20.0]], dtype=torch.float32),
            motif_logits=torch.zeros((1, TACTICAL_MOTIF_DIM), dtype=torch.float32),
        ),
        SimpleNamespace(
            **batch.__dict__,
            board=SimpleNamespace(legal_move_mask=torch.tensor([[True, True, True]])),
            search_sensitivity_mask=torch.tensor([[True, False, True]]),
            step_search_sensitivity_mask=torch.tensor(
                [[[True, False, True]], [[True, False, True]]],
            ),
            rank_stability_targets=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32),
            improvement_targets=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32),
            step_rank_stability_targets=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32).unsqueeze(0).expand(2, -1, -1),
            step_improvement_targets=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32).unsqueeze(0).expand(2, -1, -1),
            step_halting_targets=torch.tensor([[0.0], [1.0]], dtype=torch.float32),
            step_halting_mask=torch.tensor([[False], [True]], dtype=torch.bool),
            branch_move_targets=torch.tensor(
                [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
                dtype=torch.float32,
            ),
            branch_reply_targets=torch.tensor(
                [[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]],
                dtype=torch.float32,
            ),
            branch_reply_legal_masks=torch.tensor([[[True, True, False], [True, True, False]]]),
            branch_hazard_targets=torch.tensor([[0.1, 0.6]], dtype=torch.float32),
            branch_continuation_targets=torch.tensor([[0, 1]], dtype=torch.long),
            branch_wdl_targets=torch.tensor(
                [[[0.7, 0.2, 0.1], [0.2, 0.5, 0.3]]],
                dtype=torch.float32,
            ),
            branch_diversity_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
            branch_uncertainty_targets=torch.tensor([[0.90, 0.93]], dtype=torch.float32),
            step_policy_targets=torch.tensor(
                [[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]],
                dtype=torch.float32,
            ),
            halting_benefit_targets=torch.tensor([0.0], dtype=torch.float32),
            move_criticality_targets=torch.tensor([0.0], dtype=torch.float32),
            step_halting_benefit_targets=torch.tensor([[0.0], [0.0]], dtype=torch.float32),
            motif_targets=torch.zeros((1, TACTICAL_MOTIF_DIM), dtype=torch.float32),
            motif_mask=torch.zeros((1,), dtype=torch.bool),
        ),
    )

    assert "mate_distance_loss" in train_metrics
    assert "conversion_loss" in train_metrics
    assert "top_n_ranking_loss" in train_metrics
    assert "branch_reply_loss" in trace_metrics
    assert "branch_continuation_loss" in trace_metrics
    assert "branch_wdl_loss" in trace_metrics
    assert "branch_diversity_loss" in trace_metrics
    assert "branch_uncertainty_loss" in trace_metrics
    assert "motif_loss" in trace_metrics
    assert "move_criticality_loss" in trace_metrics
    assert "mate_distance_loss" in trace_metrics
    assert "conversion_loss" in trace_metrics
