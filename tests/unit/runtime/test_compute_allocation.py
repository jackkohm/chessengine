"""Multi-regime compute allocation evaluation (bounded depth vs trace supervision)."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.compute_allocation import (
    ComputeRegimeSpec,
    RegimeEvaluation,
    evaluate_compute_regimes,
    rank_regimes_by_efficiency,
    select_regime_min_steps_subject_to_policy_floor,
    summarize_regime_metrics,
)


def _sample_batch():
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))
    return build_search_trace_batch(records, num_recurrent_steps=3)


def test_summarize_regime_metrics_has_core_keys() -> None:
    batch = _sample_batch()
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=3))
    from neuralchessengine.runtime.adaptive_inference import adaptive_recurrent_inference

    r = adaptive_recurrent_inference(
        planner,
        batch.board,
        min_steps=1,
        max_steps=2,
        halting_check=lambda _s, _o: False,
    )
    m = summarize_regime_metrics(
        r.outputs,
        batch,
        steps_used=r.steps_used,
        halted_early=r.halted_early,
    )
    for key in (
        "steps_used",
        "halted_early",
        "policy_soft_ce",
        "policy_top1_acc",
        "halting_benefit_mse",
        "mean_sigmoid_halting",
        "final_step_policy_soft_ce",
    ):
        assert key in m
        assert torch.isfinite(torch.tensor(m[key]))


def test_different_max_steps_changes_steps_used() -> None:
    torch.manual_seed(0)
    batch = _sample_batch()
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8))

    low = ComputeRegimeSpec(name="low_cap", min_steps=1, max_steps=2, halting_check=lambda _s, _o: False)
    high = ComputeRegimeSpec(name="high_cap", min_steps=1, max_steps=5, halting_check=lambda _s, _o: False)

    report = evaluate_compute_regimes(planner, batch, [low, high])
    by_name = {e.name: e.metrics for e in report.regimes}
    assert by_name["low_cap"]["steps_used"] == 2.0
    assert by_name["high_cap"]["steps_used"] == 5.0


def test_select_regime_picks_min_steps_when_floor_met() -> None:
    evals = [
        RegimeEvaluation("cheap", {"policy_top1_acc": 0.9, "steps_used": 2.0}),
        RegimeEvaluation("dear", {"policy_top1_acc": 0.95, "steps_used": 8.0}),
    ]
    assert select_regime_min_steps_subject_to_policy_floor(evals, min_policy_top1=0.85) == "cheap"


def test_rank_regimes_prefers_accuracy_over_compute_when_weight_small() -> None:
    evals = [
        RegimeEvaluation("a", {"policy_top1_acc": 0.5, "steps_used": 2.0}),
        RegimeEvaluation("b", {"policy_top1_acc": 0.4, "steps_used": 2.0}),
    ]
    ranked = rank_regimes_by_efficiency(evals, compute_penalty=0.0)
    assert ranked[0][0] == "a"


def test_microplan_regime_records_invocation_in_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    batch = _sample_batch()
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))
    root_fens = [r.fen for r in records]

    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8))

    fake_result = mock.Mock()
    fake_result.selected_moves = [[0, 1], [0, 1]]
    fake_result.child_uncertainty = torch.zeros(2, 2)

    monkeypatch.setattr(
        "neuralchessengine.runtime.research_microplan_inference.run_micro_planner",
        lambda *_a, **_k: fake_result,
    )

    spec = ComputeRegimeSpec(
        name="micro_once",
        microplan=True,
        min_steps=1,
        max_steps=3,
        max_recurrent_steps_before_micro=3,
        min_steps_before_micro_trigger=1,
        min_steps_before_halting=1,
        micro_trigger=lambda _step, _out: True,
        post_microplan_refinement_steps=1,
    )

    report = evaluate_compute_regimes(planner, batch, [spec], root_fens=root_fens)
    m = report.regimes[0].metrics
    assert m.get("microplan_invoked", 0.0) == 1.0
    assert m["total_recurrent_steps"] >= m["steps_used"]

