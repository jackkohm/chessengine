"""Backward compatibility and round-trip tests for optional principal-variation fields."""

import json
from pathlib import Path

from neuralchessengine.data.search_trace import (
    SearchSnapshot,
    SearchTraceRecord,
    dumps_search_trace_line,
    load_search_trace_records,
)


def test_fixture_records_have_empty_principal_variations() -> None:
    fixture_path = Path("tests/fixtures/search_traces/sample_trace.jsonl")
    records = load_search_trace_records(fixture_path)
    for record in records:
        for snapshot in record.snapshots:
            assert snapshot.principal_variations == ()


def test_load_search_trace_records_parses_optional_principal_variations(tmp_path: Path) -> None:
    line = json.dumps(
        {
            "fen": "8/8/8/8/8/8/8/k6K w - - 0 1",
            "snapshots": [
                {
                    "budget": 1,
                    "ranked_moves": ["a1a2", "a1b1"],
                    "principal_variations": [["a1a2", "a7a6"], ["a1b1", "b7b6"]],
                }
            ],
            "branches": [
                {
                    "move": "a1a2",
                    "reply_move": "a7a6",
                    "wdl": [0.34, 0.33, 0.33],
                    "hazard": 0.0,
                },
                {
                    "move": "a1b1",
                    "reply_move": "b7b6",
                    "wdl": [0.34, 0.33, 0.33],
                    "hazard": 0.0,
                },
            ],
            "wdl": [0.0, 0.0, 0.0],
            "mate_distance": [0, 0, 0, 0, 0, 0],
            "conversion": [0, 0, 0, 0],
            "move_quality": [0, 0, 0, 0, 0, 0, 0, 0],
            "collapse": [0, 0, 0, 0],
        }
    )
    path = tmp_path / "one.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    records = load_search_trace_records(path)

    assert len(records) == 1
    snap = records[0].snapshots[0]
    assert snap.principal_variations == (("a1a2", "a7a6"), ("a1b1", "b7b6"))


def test_dumps_and_load_round_trip_preserves_principal_variations(tmp_path: Path) -> None:
    record = SearchTraceRecord(
        fen="8/8/8/8/8/8/8/k6K w - - 0 1",
        snapshots=(
            SearchSnapshot(
                budget=2,
                ranked_moves=("a1a2", "a1b1"),
                principal_variations=(("a1a2", "h7h6"), ("a1b1", "b7b6")),
            ),
        ),
        branches=(),
        wdl=(0.0, 0.0, 0.0),
        mate_distance=(0, 0, 0, 0, 0, 0),
        conversion=(0, 0, 0, 0),
        move_quality=(0, 0, 0, 0, 0, 0, 0, 0),
        collapse=(0, 0, 0, 0),
    )
    path = tmp_path / "roundtrip.jsonl"
    path.write_text(dumps_search_trace_line(record) + "\n", encoding="utf-8")
    loaded = load_search_trace_records(path)[0]

    assert loaded == record
