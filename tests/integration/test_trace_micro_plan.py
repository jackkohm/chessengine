def test_trace_micro_plan_runs_on_fixture() -> None:
    from neuralchessengine.search.micro_planner import run_trace_micro_plan

    summary = run_trace_micro_plan(num_branches=2)

    assert summary["num_positions"] == 2
    assert summary["num_branches"] == 2
    assert len(summary["selected_moves"]) == 2
    assert len(summary["selected_moves"][0]) == 2
    assert summary["mean_child_uncertainty"] > 0.0
