from pathlib import Path

from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch
from neuralchessengine.data.synthetic import build_synthetic_trace_batch


def test_search_trace_batch_includes_mate_distance_and_conversion_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    assert batch.mate_distance_targets.shape == (2, 6)
    assert batch.conversion_targets.shape == (2, 4)


def test_synthetic_trace_batch_includes_extended_value_targets() -> None:
    batch = build_synthetic_trace_batch(batch_size=2)

    assert batch.mate_distance_targets.shape == (2, 6)
    assert batch.conversion_targets.shape == (2, 4)
