from pathlib import Path

from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_search_trace_batch_derives_sparse_stability_and_improvement_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    c7c5 = move_to_index("c7c5")
    e7e5 = move_to_index("e7e5")
    g2g3 = move_to_index("g2g3")
    g2g4 = move_to_index("g2g4")

    assert batch.rank_stability_targets.shape == batch.policy_targets.shape
    assert batch.improvement_targets.shape == batch.policy_targets.shape
    assert float(batch.improvement_targets[0, c7c5]) == 1.0
    assert float(batch.rank_stability_targets[0, c7c5]) == 1.0
    assert float(batch.rank_stability_targets[0, e7e5]) == 0.0
    assert float(batch.improvement_targets[1, g2g3]) == 1.0
    assert float(batch.rank_stability_targets[1, g2g4]) == 0.0
