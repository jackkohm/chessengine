import pytest
from pathlib import Path

from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.data.search_trace import SearchSnapshot, SearchTraceRecord, load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_build_search_trace_batch_aligns_budget_steps_and_derives_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    assert batch.board.square_tokens.shape == (2, 64)
    assert batch.step_policy_targets.shape == (3, 2, batch.policy_targets.shape[1])
    assert batch.policy_targets.shape == (2, batch.step_policy_targets.shape[-1])
    assert int(batch.step_policy_targets[0, 0].argmax().item()) == move_to_index("e7e5")
    assert int(batch.policy_targets[0].argmax().item()) == move_to_index("c7c5")
    assert batch.mate_distance_targets.tolist() == [
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    ]
    assert batch.conversion_targets.tolist() == [
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]
    assert batch.uncertainty_targets.tolist() == [0.5, 0.5]
    assert batch.move_criticality_targets.tolist() == [0.75, 0.75]
    assert batch.halting_targets.tolist() == [1.0, 1.0]
    assert batch.halting_benefit_targets.tolist() == [0.5, 0.5]

    assert batch.step_halting_targets.shape == (3, 2)
    assert batch.step_halting_mask.tolist() == [
        [False, False],
        [True, True],
        [True, True],
    ]
    assert batch.step_halting_targets[1, 0].item() == 0.0
    assert batch.step_halting_targets[2, 0].item() == 1.0
    assert batch.step_halting_benefit_targets[1].tolist() == [0.5, 0.5]
    assert batch.step_halting_benefit_targets[2].tolist() == [0.0, 0.0]
    assert batch.step_rank_stability_targets.shape == (3, 2, batch.policy_targets.shape[1])
    assert batch.step_improvement_targets.shape == batch.step_rank_stability_targets.shape
    assert batch.step_search_sensitivity_mask.shape == batch.step_rank_stability_targets.shape


def test_build_search_trace_batch_uses_requested_horizon_for_derived_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=2)

    assert batch.uncertainty_targets.tolist() == [1.0, 1.0]
    assert batch.move_criticality_targets.tolist() == [1.0, 1.0]
    assert batch.halting_targets.tolist() == [0.0, 0.0]
    assert batch.halting_benefit_targets.tolist() == [0.5, 0.5]


def test_build_search_trace_batch_masks_shorter_traces_in_mixed_batch() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))
    shorter_second = SearchTraceRecord(
        fen=records[1].fen,
        snapshots=records[1].snapshots[:1],
        branches=records[1].branches,
        wdl=records[1].wdl,
        mate_distance=records[1].mate_distance,
        conversion=records[1].conversion,
        move_quality=records[1].move_quality,
        collapse=records[1].collapse,
    )

    batch = build_search_trace_batch([records[0], shorter_second], num_recurrent_steps=3)

    assert batch.step_policy_mask.tolist() == [
        [True, True],
        [True, False],
        [True, False],
    ]
    assert int(batch.policy_targets[1].argmax().item()) == move_to_index("g2g4")
    assert batch.step_policy_targets[1, 1].sum().item() == 0.0
    assert batch.step_policy_targets[2, 1].sum().item() == 0.0
    assert bool(batch.step_search_sensitivity_mask[1, 1].any().item()) is False
    assert bool(batch.step_search_sensitivity_mask[2, 1].any().item()) is False
    assert batch.step_halting_mask[:, 1].tolist() == [False, False, False]
    assert batch.step_improvement_targets[:, 1].sum().item() == 0.0


def test_build_search_trace_batch_rejects_mismatched_budget_schedules() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))
    mismatched_second = SearchTraceRecord(
        fen=records[1].fen,
        snapshots=(
            SearchSnapshot(budget=1, ranked_moves=records[1].snapshots[0].ranked_moves),
            SearchSnapshot(budget=4, ranked_moves=records[1].snapshots[1].ranked_moves),
            SearchSnapshot(budget=8, ranked_moves=records[1].snapshots[2].ranked_moves),
        ),
        branches=records[1].branches,
        wdl=records[1].wdl,
        mate_distance=records[1].mate_distance,
        conversion=records[1].conversion,
        move_quality=records[1].move_quality,
        collapse=records[1].collapse,
    )

    with pytest.raises(ValueError, match="same selected budget schedule"):
        build_search_trace_batch([records[0], mismatched_second], num_recurrent_steps=3)
