"""Halting-benefit targets: bounded rank-regret supervision from multi-budget snapshots."""

from pathlib import Path

import pytest
import torch

from neuralchessengine.data.search_trace import SearchSnapshot, SearchTraceRecord, load_search_trace_records
from neuralchessengine.data.search_trace_batch import (
    _derive_halting_benefit_targets,
    _derive_step_halting,
    _derive_step_halting_benefit,
    build_search_trace_batch,
)


def test_rank_improvement_of_eventual_winner_is_bounded_in_zero_one() -> None:
    """Full-horizon benefit: normalized rank drop for the move that wins at max budget."""
    snapshots = (
        SearchSnapshot(budget=1, ranked_moves=("e7e5", "c7c5", "g8f6")),
        SearchSnapshot(budget=2, ranked_moves=("c7c5", "e7e5", "g8f6")),
        SearchSnapshot(budget=4, ranked_moves=("c7c5", "e7e5", "g8f6")),
    )
    selected = [snapshots]
    out = _derive_halting_benefit_targets(selected)
    # Champion c7c5: rank 1 -> 0 over a 3-line list => (1 - 0) / (3 - 1) = 0.5
    assert out.shape == (1,)
    assert out[0].item() == pytest.approx(0.5)


def test_step_marginal_benefit_matches_adjacent_snapshots() -> None:
    snapshots = (
        SearchSnapshot(budget=1, ranked_moves=("e7e5", "c7c5", "g8f6")),
        SearchSnapshot(budget=2, ranked_moves=("c7c5", "e7e5", "g8f6")),
        SearchSnapshot(budget=4, ranked_moves=("c7c5", "e7e5", "g8f6")),
    )
    selected = [snapshots]
    step_t = _derive_step_halting_benefit(selected, num_steps=3)
    _, mask = _derive_step_halting(selected, num_steps=3)
    assert step_t.shape == (3, 1)
    assert mask.tolist() == [[False], [True], [True]]
    assert step_t[1, 0].item() == pytest.approx(0.5)
    assert step_t[2, 0].item() == pytest.approx(0.0)


def test_fixture_batch_halting_benefit_aligns_with_sample_traces() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))
    batch = build_search_trace_batch(records, num_recurrent_steps=3)
    assert batch.halting_benefit_targets.tolist() == [0.5, 0.5]
    assert batch.step_halting_benefit_targets.shape == (3, 2)
    assert batch.step_halting_benefit_targets[1].tolist() == [0.5, 0.5]
    assert batch.step_halting_benefit_targets[2].tolist() == [0.0, 0.0]


def test_short_horizon_halting_benefit_uses_selected_prefix() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))
    batch = build_search_trace_batch(records, num_recurrent_steps=2)
    assert batch.halting_benefit_targets.tolist() == [0.5, 0.5]


def test_full_horizon_benefit_zero_with_single_snapshot() -> None:
    s = SearchSnapshot(budget=1, ranked_moves=("e2e4",))
    out = _derive_halting_benefit_targets([[s]])
    assert out[0].item() == 0.0
