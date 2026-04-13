from pathlib import Path

import pytest

from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_search_trace_batch_builds_branch_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    assert batch.branch_move_targets.shape[:2] == (2, 2)
    assert batch.branch_hazard_targets.shape == (2, 2)
    assert int(batch.branch_move_targets[0, 0].argmax().item()) == move_to_index("c7c5")
    assert float(batch.branch_hazard_targets[1, 1]) == pytest.approx(0.55)
