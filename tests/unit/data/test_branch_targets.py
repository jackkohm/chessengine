from pathlib import Path

import pytest

from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.data.search_trace import SearchBranch, SearchTraceRecord, load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_search_trace_batch_builds_branch_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    assert batch.branch_move_targets.shape[:2] == (2, 2)
    assert batch.branch_hazard_targets.shape == (2, 2)
    assert int(batch.branch_move_targets[0, 0].argmax().item()) == move_to_index("c7c5")
    assert int(batch.branch_move_targets[1, 1].argmax().item()) == move_to_index("g2g4")
    assert float(batch.branch_hazard_targets[1, 1]) == pytest.approx(0.55)


def test_search_trace_batch_rejects_illegal_branch_moves() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))
    invalid_first = SearchTraceRecord(
        fen=records[0].fen,
        snapshots=records[0].snapshots,
        branches=(
            SearchBranch(move="a1a8", reply_move="g1f3", wdl=(0.36, 0.33, 0.31), hazard=0.10),
            records[0].branches[1],
        ),
        wdl=records[0].wdl,
        mate_distance=records[0].mate_distance,
        conversion=records[0].conversion,
        move_quality=records[0].move_quality,
        collapse=records[0].collapse,
    )

    with pytest.raises(ValueError, match="illegal for trace position"):
        build_search_trace_batch([invalid_first, records[1]], num_recurrent_steps=3)
