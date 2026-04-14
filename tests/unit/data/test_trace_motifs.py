"""Tactical motif vocabulary, puzzle join, and trace batch wiring."""

from pathlib import Path

import chess
import torch

from neuralchessengine.data.puzzle_corpus import load_puzzle_corpus
from neuralchessengine.data.search_trace import (
    SearchSnapshot,
    SearchTraceRecord,
    dumps_search_trace_line,
    enrich_search_trace_records_with_puzzle_motifs,
    load_search_trace_records,
)
from neuralchessengine.data.search_trace_batch import build_search_trace_batch
from neuralchessengine.data.search_trace_supervised import build_search_trace_supervised_batch
from neuralchessengine.data.trace_motifs import (
    TACTICAL_MOTIF_DIM,
    TACTICAL_MOTIF_LABELS,
    build_puzzle_theme_join_index,
    encode_puzzle_themes_to_multi_hot,
    puzzle_join_key,
)


def test_tactical_motif_labels_are_fixed_size_and_documented_order() -> None:
    assert len(TACTICAL_MOTIF_LABELS) == TACTICAL_MOTIF_DIM
    assert TACTICAL_MOTIF_LABELS == tuple(sorted(TACTICAL_MOTIF_LABELS))


def test_encode_puzzle_themes_maps_lichess_aliases_deterministically() -> None:
    # fork + mateIn2 -> fork + mate slots; unknown tokens ignored
    vec = encode_puzzle_themes_to_multi_hot(("fork", "mateIn2", "not_a_real_theme"))
    labels = TACTICAL_MOTIF_LABELS
    assert vec[labels.index("fork")] == 1.0
    assert vec[labels.index("mate")] == 1.0
    assert sum(vec) == 2.0


def test_puzzle_join_key_matches_corpus_normalization() -> None:
    raw = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert puzzle_join_key(raw) == chess.Board(raw).fen()


def test_build_puzzle_theme_join_index_merges_duplicate_fens() -> None:
    fixture = Path(__file__).resolve().parents[2] / "fixtures" / "puzzles" / "lichess_sample.csv"
    idx = build_puzzle_theme_join_index(fixture)
    start = puzzle_join_key("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert start in idx
    assert set(idx[start]) >= {"fork", "short"}


def test_enrich_search_trace_records_joins_on_normalized_fen(tmp_path: Path) -> None:
    fixture = Path(__file__).resolve().parents[2] / "fixtures" / "puzzles" / "lichess_sample.csv"
    good_fen_raw = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    key = puzzle_join_key(good_fen_raw)
    corpus = load_puzzle_corpus(fixture)
    puzzle = next(p for p in corpus.puzzles if p.puzzle_id == "good-fen")
    assert puzzle_join_key(puzzle.start_fen) == key

    record = SearchTraceRecord(
        fen=good_fen_raw,
        snapshots=(
            SearchSnapshot(1, ("f1b5",)),
            SearchSnapshot(2, ("f1b5",)),
        ),
        branches=(),
        wdl=(0.33, 0.34, 0.33),
        mate_distance=(0.0,) * 6,
        conversion=(0.0,) * 4,
        move_quality=(0.0,) * 8,
        collapse=(0.0,) * 4,
    )
    out = enrich_search_trace_records_with_puzzle_motifs([record], corpus_path=fixture)
    assert len(out) == 1
    assert out[0].motif_matched_puzzle is True
    expected = encode_puzzle_themes_to_multi_hot(puzzle.themes)
    assert out[0].motif_multi_hot == expected
    assert sum(out[0].motif_multi_hot) >= 1.0


def test_load_search_trace_records_defaults_motif_fields_when_absent() -> None:
    path = Path(__file__).resolve().parents[2] / "fixtures" / "search_traces" / "sample_trace.jsonl"
    records = load_search_trace_records(path)
    assert records[0].motif_matched_puzzle is False
    assert records[0].motif_multi_hot == (0.0,) * TACTICAL_MOTIF_DIM


def test_load_and_roundtrip_motif_fields(tmp_path: Path) -> None:
    labels = TACTICAL_MOTIF_LABELS
    vec = [0.0] * TACTICAL_MOTIF_DIM
    vec[labels.index("fork")] = 1.0
    record = SearchTraceRecord(
        fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        snapshots=(SearchSnapshot(1, ("e2e4",)),),
        branches=(),
        wdl=(1.0, 0.0, 0.0),
        mate_distance=(0.0,) * 6,
        conversion=(0.0,) * 4,
        move_quality=(0.0,) * 8,
        collapse=(0.0,) * 4,
        motif_multi_hot=tuple(vec),
        motif_matched_puzzle=True,
    )
    path = tmp_path / "t.jsonl"
    path.write_text(dumps_search_trace_line(record) + "\n", encoding="utf-8")
    loaded = load_search_trace_records(path)[0]
    assert loaded.motif_matched_puzzle is True
    assert loaded.motif_multi_hot == tuple(vec)


def test_build_search_trace_supervised_batch_exposes_motif_tensors() -> None:
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    record = SearchTraceRecord(
        fen=fen,
        snapshots=(
            SearchSnapshot(1, ("f1b5", "a2a3")),
            SearchSnapshot(2, ("f1b5", "a2a3")),
            SearchSnapshot(4, ("f1b5", "a2a3")),
        ),
        branches=(),
        wdl=(0.33, 0.34, 0.33),
        mate_distance=(0.0,) * 6,
        conversion=(0.0,) * 4,
        move_quality=(0.0,) * 8,
        collapse=(0.0,) * 4,
        motif_multi_hot=encode_puzzle_themes_to_multi_hot(("fork", "middlegame")),
        motif_matched_puzzle=True,
    )
    batch = build_search_trace_supervised_batch([record])
    assert batch.motif_targets.shape == (1, TACTICAL_MOTIF_DIM)
    assert batch.motif_mask.shape == (1,)
    assert batch.motif_mask[0].item() is True
    assert batch.motif_targets[0, TACTICAL_MOTIF_LABELS.index("fork")].item() == 1.0


def test_build_search_trace_batch_exposes_motif_tensors() -> None:
    records = load_search_trace_records(
        Path(__file__).resolve().parents[2] / "fixtures" / "search_traces" / "sample_trace.jsonl"
    )
    # Need legal branches for build_search_trace_batch
    batch = build_search_trace_batch(records, num_recurrent_steps=3)
    assert batch.motif_targets.shape == (len(records), TACTICAL_MOTIF_DIM)
    assert batch.motif_mask.shape == (len(records),)
    assert not batch.motif_mask.any()

