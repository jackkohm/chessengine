import math

import pytest
import torch


EXPECTED_TRACE_DISTILL_METRICS = (
    "loss",
    "policy_loss",
    "step_policy_loss",
    "rank_stability_loss",
    "improvement_loss",
    "step_rank_stability_loss",
    "step_improvement_loss",
    "step_halting_loss",
    "branch_move_loss",
    "branch_reply_loss",
    "branch_hazard_loss",
    "branch_continuation_loss",
    "branch_wdl_loss",
    "branch_diversity_loss",
    "branch_uncertainty_loss",
    "wdl_loss",
    "mate_distance_loss",
    "conversion_loss",
    "move_quality_loss",
    "collapse_loss",
    "uncertainty_loss",
    "halting_loss",
    "halting_benefit_loss",
    "move_criticality_loss",
    "motif_loss",
    "step_halting_benefit_loss",
    "mean_halting_benefit_target",
    "mean_move_criticality_target",
)


def assert_expected_trace_distill_metrics(metrics: dict[str, float]) -> None:
    assert set(metrics) == set(EXPECTED_TRACE_DISTILL_METRICS)
    for key in EXPECTED_TRACE_DISTILL_METRICS:
        assert math.isfinite(metrics[key])
        assert metrics[key] >= 0.0
    component_sum = sum(
        metrics[key]
        for key in EXPECTED_TRACE_DISTILL_METRICS
        if key not in ("loss", "mean_halting_benefit_target", "mean_move_criticality_target")
    )
    assert metrics["loss"] == pytest.approx(component_sum, rel=1e-6, abs=1e-6)


def test_trace_distillation_metric_check_allows_zero_losses() -> None:
    metrics = {key: 0.0 for key in EXPECTED_TRACE_DISTILL_METRICS}

    assert_expected_trace_distill_metrics(metrics)


def test_trace_distillation_metric_check_rejects_missing_loss_components() -> None:
    metrics = {
        "loss": 0.0,
        "step_policy_loss": 0.0,
        "rank_stability_loss": 0.0,
        "improvement_loss": 0.0,
        "branch_move_loss": 0.0,
        "branch_reply_loss": 0.0,
        "branch_hazard_loss": 0.0,
        "branch_continuation_loss": 0.0,
        "branch_wdl_loss": 0.0,
        "branch_diversity_loss": 0.0,
        "branch_uncertainty_loss": 0.0,
        "mate_distance_loss": 0.0,
        "conversion_loss": 0.0,
    }

    with pytest.raises(AssertionError):
        assert_expected_trace_distill_metrics(metrics)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this smoke path")
def test_trace_distillation_runs_one_step_on_fixture() -> None:
    from neuralchessengine.training.distill_step import run_trace_distill

    metrics = run_trace_distill(num_steps=1)

    assert_expected_trace_distill_metrics(metrics)
