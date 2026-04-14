from pathlib import Path

import pytest

from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.data.search_trace import SearchSnapshot, SearchTraceRecord, load_search_trace_records
from neuralchessengine.data.search_trace_supervised import build_search_trace_supervised_batch


FIXTURE_PATH = Path("tests/fixtures/search_traces/sample_trace.jsonl")


def test_build_search_trace_supervised_batch_projects_real_targets_into_trace_batch() -> None:
    records = load_search_trace_records(FIXTURE_PATH)

    batch = build_search_trace_supervised_batch(records)

    assert batch.board.square_tokens.shape == (2, 64)
    assert int(batch.policy_targets[0].argmax().item()) == move_to_index("c7c5")
    assert int(batch.policy_targets[1].argmax().item()) == move_to_index("g2g3")
    assert batch.top_n_policy_indices.tolist() == [
        [move_to_index("c7c5"), move_to_index("e7e5"), move_to_index("g8f6")],
        [move_to_index("g2g3"), move_to_index("f2f3"), move_to_index("g2g4")],
    ]
    assert batch.top_n_policy_mask.tolist() == [[True, True, True], [True, True, True]]
    assert batch.wdl_targets.tolist()[0] == pytest.approx([0.33, 0.34, 0.33])
    assert batch.wdl_targets.tolist()[1] == pytest.approx([0.10, 0.80, 0.10])
    assert batch.mate_distance_targets.tolist() == [
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    ]
    assert batch.conversion_targets.tolist() == [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
    assert batch.move_quality_targets.tolist() == [
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    assert batch.collapse_targets.tolist() == [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
    assert batch.uncertainty_targets.tolist() == [0.5, 0.5]
    assert batch.halting_targets.tolist() == [1.0, 1.0]


def test_build_search_trace_supervised_batch_masks_missing_deepest_top_n_ranks() -> None:
    record = load_search_trace_records(FIXTURE_PATH)[0]
    shortened = SearchTraceRecord(
        fen=record.fen,
        snapshots=(
            record.snapshots[0],
            record.snapshots[1],
            SearchSnapshot(
                budget=record.snapshots[2].budget,
                ranked_moves=record.snapshots[2].ranked_moves[:2],
            ),
        ),
        branches=record.branches,
        wdl=record.wdl,
        mate_distance=record.mate_distance,
        conversion=record.conversion,
        move_quality=record.move_quality,
        collapse=record.collapse,
    )

    batch = build_search_trace_supervised_batch([shortened])

    assert batch.top_n_policy_indices.tolist() == [[move_to_index("c7c5"), move_to_index("e7e5"), 0]]
    assert batch.top_n_policy_mask.tolist() == [[True, True, False]]


def test_build_search_trace_supervised_batch_rejects_duplicate_deepest_top_move_and_second_rank() -> None:
    record = load_search_trace_records(FIXTURE_PATH)[0]
    duplicate = SearchTraceRecord(
        fen=record.fen,
        snapshots=(
            record.snapshots[0],
            record.snapshots[1],
            SearchSnapshot(budget=record.snapshots[2].budget, ranked_moves=("c7c5", "c7c5", "g8f6")),
        ),
        branches=record.branches,
        wdl=record.wdl,
        mate_distance=record.mate_distance,
        conversion=record.conversion,
        move_quality=record.move_quality,
        collapse=record.collapse,
    )

    with pytest.raises(ValueError, match="deepest top-N ranked moves must be unique"):
        build_search_trace_supervised_batch([duplicate])


def test_build_search_trace_supervised_batch_rejects_duplicate_deepest_second_and_third_rank() -> None:
    record = load_search_trace_records(FIXTURE_PATH)[0]
    duplicate = SearchTraceRecord(
        fen=record.fen,
        snapshots=(
            record.snapshots[0],
            record.snapshots[1],
            SearchSnapshot(budget=record.snapshots[2].budget, ranked_moves=("c7c5", "e7e5", "e7e5")),
        ),
        branches=record.branches,
        wdl=record.wdl,
        mate_distance=record.mate_distance,
        conversion=record.conversion,
        move_quality=record.move_quality,
        collapse=record.collapse,
    )

    with pytest.raises(ValueError, match="deepest top-N ranked moves must be unique"):
        build_search_trace_supervised_batch([duplicate])


def test_build_search_trace_supervised_batch_requires_at_least_two_snapshots() -> None:
    record = load_search_trace_records(FIXTURE_PATH)[0]
    truncated = SearchTraceRecord(
        fen=record.fen,
        snapshots=(record.snapshots[0],),
        branches=record.branches,
        wdl=record.wdl,
        mate_distance=record.mate_distance,
        conversion=record.conversion,
        move_quality=record.move_quality,
        collapse=record.collapse,
    )

    with pytest.raises(ValueError, match="at least two snapshots"):
        build_search_trace_supervised_batch([truncated])


def test_build_search_trace_supervised_batch_rejects_illegal_deepest_top_move() -> None:
    record = load_search_trace_records(FIXTURE_PATH)[0]
    illegal = SearchTraceRecord(
        fen=record.fen,
        snapshots=(
            record.snapshots[0],
            record.snapshots[1],
            SearchSnapshot(budget=record.snapshots[2].budget, ranked_moves=("e2e4", "c7c5", "g8f6")),
        ),
        branches=record.branches,
        wdl=record.wdl,
        mate_distance=record.mate_distance,
        conversion=record.conversion,
        move_quality=record.move_quality,
        collapse=record.collapse,
    )

    with pytest.raises(ValueError, match="deepest top-ranked move e2e4 is illegal"):
        build_search_trace_supervised_batch([illegal])


def test_build_search_trace_supervised_batch_rejects_illegal_deepest_second_ranked_move() -> None:
    record = load_search_trace_records(FIXTURE_PATH)[0]
    illegal = SearchTraceRecord(
        fen=record.fen,
        snapshots=(
            record.snapshots[0],
            record.snapshots[1],
            SearchSnapshot(budget=record.snapshots[2].budget, ranked_moves=("c7c5", "e2e4", "g8f6")),
        ),
        branches=record.branches,
        wdl=record.wdl,
        mate_distance=record.mate_distance,
        conversion=record.conversion,
        move_quality=record.move_quality,
        collapse=record.collapse,
    )

    with pytest.raises(ValueError, match="deepest ranked move e2e4 is illegal"):
        build_search_trace_supervised_batch([illegal])


def test_build_search_trace_supervised_batch_rejects_invalid_deepest_third_ranked_move() -> None:
    record = load_search_trace_records(FIXTURE_PATH)[0]
    invalid = SearchTraceRecord(
        fen=record.fen,
        snapshots=(
            record.snapshots[0],
            record.snapshots[1],
            SearchSnapshot(budget=record.snapshots[2].budget, ranked_moves=("c7c5", "e7e5", "not-a-move")),
        ),
        branches=record.branches,
        wdl=record.wdl,
        mate_distance=record.mate_distance,
        conversion=record.conversion,
        move_quality=record.move_quality,
        collapse=record.collapse,
    )

    with pytest.raises(ValueError, match="deepest ranked move not-a-move is not valid UCI"):
        build_search_trace_supervised_batch([invalid])


def test_build_search_trace_supervised_batch_rejects_illegal_earlier_top_move() -> None:
    record = load_search_trace_records(FIXTURE_PATH)[0]
    illegal = SearchTraceRecord(
        fen=record.fen,
        snapshots=(
            SearchSnapshot(budget=record.snapshots[0].budget, ranked_moves=("e2e4", "e7e5", "c7c5")),
            record.snapshots[1],
            record.snapshots[2],
        ),
        branches=record.branches,
        wdl=record.wdl,
        mate_distance=record.mate_distance,
        conversion=record.conversion,
        move_quality=record.move_quality,
        collapse=record.collapse,
    )

    with pytest.raises(ValueError, match="top-ranked move e2e4 is illegal"):
        build_search_trace_supervised_batch([illegal])


def test_build_search_trace_supervised_batch_rejects_invalid_earlier_top_move() -> None:
    record = load_search_trace_records(FIXTURE_PATH)[0]
    invalid = SearchTraceRecord(
        fen=record.fen,
        snapshots=(
            SearchSnapshot(budget=record.snapshots[0].budget, ranked_moves=("not-a-move", "e7e5", "c7c5")),
            record.snapshots[1],
            record.snapshots[2],
        ),
        branches=record.branches,
        wdl=record.wdl,
        mate_distance=record.mate_distance,
        conversion=record.conversion,
        move_quality=record.move_quality,
        collapse=record.collapse,
    )

    with pytest.raises(ValueError, match="top-ranked move not-a-move is not valid UCI"):
        build_search_trace_supervised_batch([invalid])
