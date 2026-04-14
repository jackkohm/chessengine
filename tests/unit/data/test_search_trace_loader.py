from pathlib import Path

from neuralchessengine.data.search_trace import SearchTraceRecord, load_search_trace_records


def test_load_search_trace_records_parses_multi_budget_jsonl_fixture() -> None:
    fixture_path = Path("tests/fixtures/search_traces/sample_trace.jsonl")

    records = load_search_trace_records(fixture_path)

    assert len(records) == 2
    assert records[0].fen == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    assert [snapshot.budget for snapshot in records[0].snapshots] == [1, 2, 4]
    assert records[0].snapshots[0].ranked_moves[0] == "e7e5"
    assert records[0].snapshots[-1].ranked_moves[0] == "c7c5"
    assert records[1].snapshots[-1].ranked_moves[0] == "g2g3"
    assert len(records[0].branches) == 2
    assert records[0].branches[0].move == "c7c5"
    assert records[0].branches[0].reply_move == "g1f3"
    assert records[0].branches[0].wdl == (0.36, 0.33, 0.31)
    assert records[0].branches[0].hazard == 0.10
    assert records[1].branches[1].move == "g2g4"
    assert records[0].mate_distance == (0, 0, 0, 1, 0, 0)
    assert records[1].conversion == (1, 0, 0, 0)


def test_load_search_trace_records_defaults_missing_optional_label_keys(tmp_path: Path) -> None:
    """Older JSONL may omit label vectors; defaults match legacy zero supervision."""
    path = tmp_path / "partial.jsonl"
    path.write_text(
        '{"fen":"8/8/8/8/8/8/8/k6K w - - 0 1",'
        '"snapshots":[{"budget":1,"ranked_moves":["h1h2","h1g2"]},{"budget":2,"ranked_moves":["h1h2","h1g2"]}],'
        '"branches":[{"move":"h1h2","reply_move":"a1a2"},{"move":"h1g2","reply_move":"a1a2"}]}\n',
        encoding="utf-8",
    )
    records = load_search_trace_records(path)
    assert len(records) == 1
    r = records[0]
    assert isinstance(r, SearchTraceRecord)
    assert r.wdl == (0.0, 0.0, 0.0)
    assert r.branches[0].wdl == (0.0, 0.0, 0.0)
    assert r.branches[0].hazard == 0.0
