from pathlib import Path

import pytest

from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_summary import summarize_search_trace_records


def test_summarize_search_trace_records_reports_fixture_frequencies_and_coverage() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    summary = summarize_search_trace_records(records)

    assert summary.total_records == 2
    assert summary.snapshot_count_frequencies == {3: 2}
    assert summary.budget_schedule_frequencies == {(1, 2, 4): 2}
    assert summary.average_branch_count == pytest.approx(2.0)
    assert summary.average_top_move_churn == pytest.approx(0.5)
    assert summary.label_coverage_counts == {
        "wdl": 2,
        "mate_distance": 2,
        "conversion": 2,
        "move_quality": 2,
        "collapse": 2,
    }
