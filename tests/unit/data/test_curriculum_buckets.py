"""Tests for curriculum bucket taxonomy and stratified sampling."""

import random

import chess
import pytest

from neuralchessengine.data.curriculum_buckets import (
    CurriculumBucket,
    DRAWISH_WDL_THRESHOLD,
    bucket_for_endgame_corpus,
    bucket_for_fen,
    bucket_for_policy_trap,
    bucket_for_puzzle,
    bucket_for_search_trace,
    iter_stratified_schedule,
    normalize_bucket_weights,
    sample_stratified_index,
)
from neuralchessengine.data.endgame_corpus import EndgameCorpusRecord, EndgameWDL
from neuralchessengine.data.policy_trap_corpus import PolicyTrapRecord
from neuralchessengine.data.puzzle_corpus import PuzzleCorpusRecord, PuzzleSource
from neuralchessengine.data.search_trace import SearchTraceRecord


def test_curriculum_bucket_enum_is_stable_string_enum() -> None:
    assert CurriculumBucket.OPENING.value == "opening"
    assert CurriculumBucket.MIDDLEGAME.value == "middlegame"
    assert CurriculumBucket.ENDGAME.value == "endgame"
    assert CurriculumBucket.TACTICAL.value == "tactical"
    assert CurriculumBucket.POLICY_TRAP.value == "policy_trap"
    assert CurriculumBucket.DRAWISH_REPETITION.value == "drawish_repetition"


def test_bucket_for_fen_starting_position_is_opening() -> None:
    assert bucket_for_fen(chess.STARTING_FEN) is CurriculumBucket.OPENING


def test_bucket_for_fen_classifies_endgame_by_material() -> None:
    # KRK — few pieces => endgame phase bucket
    fen = "8/8/8/8/8/8/4k3/4K2R w - - 0 1"
    assert bucket_for_fen(fen) is CurriculumBucket.ENDGAME


def test_bucket_for_fen_classifies_middlegame() -> None:
    # fullmove 15, still high material — not opening book depth, not simplified endgame
    fen = "r1bq1rk1/ppp2ppp/2n2n2/3pp3/2B5/2NPP3/PPP3PP/R1BQ1RK1 w - - 0 15"
    assert bucket_for_fen(fen) is CurriculumBucket.MIDDLEGAME


def test_bucket_for_puzzle_is_tactical() -> None:
    record = PuzzleCorpusRecord(
        puzzle_id="x",
        start_fen=chess.STARTING_FEN,
        solution_moves=("e2e4",),
        rating=None,
        themes=("fork",),
        source=PuzzleSource.LICHESS,
        game_url=None,
        opening_tags=(),
    )
    assert bucket_for_puzzle(record) is CurriculumBucket.TACTICAL


def test_bucket_for_endgame_corpus_is_endgame() -> None:
    record = EndgameCorpusRecord(
        start_fen="4k3/8/8/8/8/8/4K3/7R w - - 0 1",
        wdl=EndgameWDL.WIN,
        dtm=1,
        dtz=1,
        source="test",
        piece_count=3,
    )
    assert bucket_for_endgame_corpus(record) is CurriculumBucket.ENDGAME


def test_bucket_for_policy_trap_is_policy_trap() -> None:
    record = PolicyTrapRecord(
        root_fen=chess.STARTING_FEN,
        trap_move_uci="e2e4",
        safe_move_uci="e2e3",
        refutation_move_uci="e7e5",
        source="test",
        themes=("theme",),
    )
    assert bucket_for_policy_trap(record) is CurriculumBucket.POLICY_TRAP


def _minimal_search_trace(fen: str, wdl: tuple[float, float, float]) -> SearchTraceRecord:
    return SearchTraceRecord(
        fen=fen,
        snapshots=(),
        branches=(),
        wdl=wdl,
        mate_distance=(0.0,) * 6,
        conversion=(0.0,) * 4,
        move_quality=(0.0,) * 8,
        collapse=(0.0,) * 4,
    )


def test_bucket_for_search_trace_drawish_when_draw_mass_dominates() -> None:
    fen = "r1bq1rk1/ppp2ppp/2n2n2/3pp3/2B5/2NPP3/PPP3PP/R1BQ1RK1 w - - 0 15"
    wdl = (0.15, DRAWISH_WDL_THRESHOLD + 0.05, 0.2)
    assert bucket_for_search_trace(_minimal_search_trace(fen, wdl)) is CurriculumBucket.DRAWISH_REPETITION


def test_bucket_for_search_trace_uses_fen_when_not_drawish() -> None:
    fen = "r1bq1rk1/ppp2ppp/2n2n2/3pp3/2B5/2NPP3/PPP3PP/R1BQ1RK1 w - - 0 15"
    wdl = (0.4, 0.2, 0.4)
    assert bucket_for_search_trace(_minimal_search_trace(fen, wdl)) is CurriculumBucket.MIDDLEGAME


def test_normalize_bucket_weights_fills_missing_with_zero() -> None:
    w = normalize_bucket_weights({CurriculumBucket.OPENING: 1.0})
    assert w[CurriculumBucket.OPENING] == 1.0
    assert w[CurriculumBucket.MIDDLEGAME] == 0.0


def test_sample_stratified_index_respects_weights_deterministic_rng() -> None:
    # indices 0,1 opening; index 2 tactical — weight tactical 10x => should pick 2 often
    buckets = (
        CurriculumBucket.OPENING,
        CurriculumBucket.OPENING,
        CurriculumBucket.TACTICAL,
    )
    weights = {
        CurriculumBucket.OPENING: 1.0,
        CurriculumBucket.TACTICAL: 100.0,
    }
    rng = random.Random(42)
    counts = [0, 0, 0]
    for _ in range(500):
        idx = sample_stratified_index(buckets, weights, rng)
        counts[idx] += 1
    assert counts[2] > counts[0] + counts[1]


def test_iter_stratified_schedule_yields_expected_length() -> None:
    buckets = (CurriculumBucket.OPENING, CurriculumBucket.MIDDLEGAME)
    weights = {CurriculumBucket.OPENING: 1.0, CurriculumBucket.MIDDLEGAME: 1.0}
    rng = random.Random(0)
    out = list(iter_stratified_schedule(buckets, weights, 20, rng=rng))
    assert len(out) == 20
    assert all(0 <= i < 2 for i in out)


def test_sample_stratified_index_raises_when_all_weights_zero() -> None:
    buckets = (CurriculumBucket.OPENING,)
    weights = {CurriculumBucket.OPENING: 0.0}
    with pytest.raises(ValueError, match="no positive"):
        sample_stratified_index(buckets, weights, random.Random(0))
