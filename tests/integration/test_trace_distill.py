def test_trace_distillation_runs_one_step_on_fixture() -> None:
    from neuralchessengine.training.distill_step import run_trace_distill

    metrics = run_trace_distill(num_steps=1)

    assert metrics["loss"] > 0.0
    assert metrics["step_policy_loss"] > 0.0
    assert metrics["rank_stability_loss"] > 0.0
    assert metrics["improvement_loss"] > 0.0
    assert metrics["branch_move_loss"] > 0.0
    assert metrics["branch_hazard_loss"] > 0.0
