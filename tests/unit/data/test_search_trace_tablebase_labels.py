"""Optional tablebase ground-truth labels joined from endgame CSV (no Syzygy binaries)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neuralchessengine.data.endgame_corpus import (
    EndgameWDL,
    build_endgame_tablebase_join_index,
    load_endgame_corpus,
)
from neuralchessengine.data.search_trace import (
    SearchBranch,
    SearchSnapshot,
    SearchTraceRecord,
    dumps_search_trace_line,
    enrich_search_trace_records_with_tablebase_labels,
    load_search_trace_records,
    normalize_fen_for_tablebase_join,
)

FIXTURE_CSV = Path(__file__).resolve().parents[2] / "fixtures" / "endgames" / "tablebase_sample.csv"


def test_normalize_fen_for_tablebase_join_matches_corpus_canonical_fen() -> None:
    result = load_endgame_corpus(FIXTURE_CSV)
    canonical = result.positions[0].start_fen
    # Same position with different halfmove/fullmove still maps through python-chess.
    variant = "4k3/8/8/8/8/8/4K3/7R w - - 3 7"
    assert normalize_fen_for_tablebase_join(variant) == normalize_fen_for_tablebase_join(canonical)


def test_build_endgame_tablebase_join_index_uses_first_on_duplicate_keys() -> None:
    idx = build_endgame_tablebase_join_index(FIXTURE_CSV)
    key = normalize_fen_for_tablebase_join("4k3/8/8/8/8/8/4K3/7R w - - 0 1")
    assert idx[key].wdl is EndgameWDL.WIN


def test_load_search_trace_records_parses_optional_tb_fields() -> None:
    path = Path(__file__).resolve().parents[2] / "fixtures" / "search_traces" / "sample_trace.jsonl"
    records = load_search_trace_records(path)
    assert all(r.tb_wdl is None and r.tb_dtm is None and r.tb_dtz is None for r in records)


def test_load_search_trace_records_roundtrips_tb_labels(tmp_path: Path) -> None:
    record = SearchTraceRecord(
        fen="8/8/8/8/8/8/8/k6K w - - 0 1",
        snapshots=(
            SearchSnapshot(budget=1, ranked_moves=("h1h2",)),
        ),
        branches=(
            SearchBranch(
                move="h1h2",
                reply_move="a1a2",
                wdl=(0.0, 0.0, 0.0),
                hazard=0.0,
            ),
        ),
        wdl=(0.0, 0.0, 0.0),
        mate_distance=(0.0,) * 6,
        conversion=(0.0,) * 4,
        move_quality=(0.0,) * 8,
        collapse=(0.0,) * 4,
        tb_wdl="draw",
        tb_dtm=None,
        tb_dtz=0,
    )
    path = tmp_path / "t.jsonl"
    path.write_text(dumps_search_trace_line(record) + "\n", encoding="utf-8")
    loaded = load_search_trace_records(path)[0]
    assert loaded.tb_wdl == "draw"
    assert loaded.tb_dtm is None
    assert loaded.tb_dtz == 0


def test_load_search_trace_records_rejects_invalid_tb_wdl(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(
        '{"fen":"8/8/8/8/8/8/8/k6K w - - 0 1",'
        '"snapshots":[{"budget":1,"ranked_moves":["h1h2"]}],'
        '"branches":[{"move":"h1h2","reply_move":"a1a2"}],'
        '"tb_wdl":"nope"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="tb_wdl"):
        load_search_trace_records(path)


def test_enrich_search_trace_records_attaches_labels_from_corpus(tmp_path: Path) -> None:
    first = load_endgame_corpus(FIXTURE_CSV).positions[0]
    fen_variant = "4k3/8/8/8/8/8/4K3/7R w - - 12 3"
    record = SearchTraceRecord(
        fen=fen_variant,
        snapshots=(SearchSnapshot(budget=1, ranked_moves=("h7h8",)),),
        branches=(
            SearchBranch(move="h7h8", reply_move="e8e7", wdl=(1 / 3, 1 / 3, 1 / 3), hazard=0.0),
            SearchBranch(move="h7a7", reply_move="e8e7", wdl=(1 / 3, 1 / 3, 1 / 3), hazard=0.0),
        ),
        wdl=(0.0, 0.0, 0.0),
        mate_distance=(0.0,) * 6,
        conversion=(0.0,) * 4,
        move_quality=(0.0,) * 8,
        collapse=(0.0,) * 4,
    )
    out = enrich_search_trace_records_with_tablebase_labels([record], corpus_path=FIXTURE_CSV)
    assert len(out) == 1
    enriched = out[0]
    assert enriched.tb_wdl == first.wdl.value
    assert enriched.tb_dtm == first.dtm
    assert enriched.tb_dtz == first.dtz


def test_enrich_leaves_unmatched_records_unchanged(tmp_path: Path) -> None:
    record = SearchTraceRecord(
        fen=chess_starting_fen_mismatch(),
        snapshots=(SearchSnapshot(budget=1, ranked_moves=("e2e4",)),),
        branches=(
            SearchBranch(move="e2e4", reply_move="e7e5", wdl=(1 / 3, 1 / 3, 1 / 3), hazard=0.0),
            SearchBranch(move="d2d4", reply_move="d7d5", wdl=(1 / 3, 1 / 3, 1 / 3), hazard=0.0),
        ),
        wdl=(0.0, 0.0, 0.0),
        mate_distance=(0.0,) * 6,
        conversion=(0.0,) * 4,
        move_quality=(0.0,) * 8,
        collapse=(0.0,) * 4,
    )
    out = enrich_search_trace_records_with_tablebase_labels([record], corpus_path=FIXTURE_CSV)
    assert out[0].tb_wdl is None
    assert out[0].tb_dtm is None
    assert out[0].tb_dtz is None


def chess_starting_fen_mismatch() -> str:
    return "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def test_dumps_omits_tb_keys_when_all_none() -> None:
    r = SearchTraceRecord(
        fen="8/8/8/8/8/8/8/k6K w - - 0 1",
        snapshots=(SearchSnapshot(budget=1, ranked_moves=("h1h2",)),),
        branches=(
            SearchBranch(move="h1h2", reply_move="a1a2", wdl=(0.0, 0.0, 0.0), hazard=0.0),
        ),
        wdl=(0.0, 0.0, 0.0),
        mate_distance=(0.0,) * 6,
        conversion=(0.0,) * 4,
        move_quality=(0.0,) * 8,
        collapse=(0.0,) * 4,
    )
    line = dumps_search_trace_line(r)
    obj = json.loads(line)
    assert "tb_wdl" not in obj
    assert "tb_dtm" not in obj
    assert "tb_dtz" not in obj
