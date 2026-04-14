import math


def test_trace_distillation_runs_one_step_on_fixture() -> None:
    from neuralchessengine.training.distill_step import run_trace_distill

    metrics = run_trace_distill(num_steps=1)

    for key in (
        "loss",
        "step_policy_loss",
        "rank_stability_loss",
        "improvement_loss",
        "branch_move_loss",
        "branch_reply_loss",
        "branch_hazard_loss",
        "branch_continuation_loss",
        "branch_wdl_loss",
        "branch_diversity_loss",
        "branch_uncertainty_loss",
        "mate_distance_loss",
        "conversion_loss",
    ):
        assert math.isfinite(metrics[key])
        assert metrics[key] > 0.0
