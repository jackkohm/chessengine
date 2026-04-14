from pathlib import Path
import math

import pytest

from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_search_trace_batch_derives_branch_uncertainty_from_branch_wdl_entropy() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    expected = -(0.36 * math.log(0.36) + 0.33 * math.log(0.33) + 0.31 * math.log(0.31)) / math.log(3.0)
    assert batch.branch_uncertainty_targets.shape == (2, 2)
    assert batch.branch_uncertainty_targets[0, 0].item() == pytest.approx(expected)
