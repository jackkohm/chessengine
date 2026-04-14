import pytest
from pathlib import Path

from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_search_trace_batch_builds_branch_reply_and_wdl_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    assert batch.branch_reply_targets.shape[:2] == (2, 2)
    assert batch.branch_reply_legal_masks.shape == batch.branch_reply_targets.shape
    assert batch.branch_wdl_targets.shape == (2, 2, 3)
    assert int(batch.branch_reply_targets[0, 0].argmax().item()) == move_to_index("g1f3")
    assert batch.branch_wdl_targets[1, 1].tolist() == pytest.approx([0.05, 0.90, 0.05])
