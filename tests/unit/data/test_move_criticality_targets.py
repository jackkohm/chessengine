"""Tests for bounded move-criticality targets derived from multi-budget search traces."""

import torch

from neuralchessengine.data.search_trace import SearchSnapshot
from neuralchessengine.data.search_trace_batch import derive_move_criticality_targets


def test_derive_move_criticality_is_bounded_and_combines_churn_and_deep_shallow() -> None:
    # Three snapshots: top moves A -> B -> B => churn = 1/2, deep-shallow A vs B => 1.0
    snaps = (
        SearchSnapshot(1, ("a2a3",)),
        SearchSnapshot(2, ("b2b3",)),
        SearchSnapshot(4, ("b2b3",)),
    )
    t = derive_move_criticality_targets([snaps])
    assert t.shape == (1,)
    expected = 0.5 * (1.0 / 2.0) + 0.5 * 1.0  # 0.25 + 0.5
    assert abs(t[0].item() - expected) < 1e-5


def test_derive_move_criticality_zero_when_stable_across_budgets() -> None:
    snaps = (
        SearchSnapshot(1, ("e2e4",)),
        SearchSnapshot(2, ("e2e4",)),
        SearchSnapshot(4, ("e2e4",)),
    )
    t = derive_move_criticality_targets([snaps])
    assert torch.allclose(t, torch.tensor([0.0], dtype=torch.float32))


def test_derive_move_criticality_batch_independent_rows() -> None:
    row0 = (
        SearchSnapshot(1, ("a2a3",)),
        SearchSnapshot(2, ("a2a3",)),
    )
    row1 = (
        SearchSnapshot(1, ("c2c3",)),
        SearchSnapshot(2, ("d2d3",)),
    )
    t = derive_move_criticality_targets([row0, row1])
    assert t.shape == (2,)
    assert t[0].item() == 0.0
    # churn 1.0, disagree 1.0 => 1.0
    assert t[1].item() == 1.0
