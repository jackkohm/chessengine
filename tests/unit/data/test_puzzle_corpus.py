from pathlib import Path

import chess
import pytest

from neuralchessengine.data.puzzle_corpus import (
    PuzzleRejectionKind,
    PuzzleSource,
    load_puzzle_corpus,
    summarize_puzzle_corpus,
)


FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "puzzles" / "lichess_sample.csv"


def test_load_puzzle_corpus_parses_accepted_lichess_rows() -> None:
    result = load_puzzle_corpus(FIXTURE)

    assert len(result.puzzles) == 2

    first = result.puzzles[0]
    assert first.puzzle_id == "good-start"
    assert first.start_fen == chess.STARTING_FEN
    assert first.solution_moves == ("e2e4", "e7e5", "g1f3")
    assert first.rating == 1500
    assert first.themes == ("fork", "short")
    assert first.source is PuzzleSource.LICHESS
    assert first.game_url == "https://lichess.org/game-1#12"
    assert first.opening_tags == ("King_Pawn_Game",)

    second = result.puzzles[1]
    assert second.puzzle_id == "good-fen"
    assert second.start_fen == "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    assert second.solution_moves == ("f1b5", "a7a6", "b5a4")
    assert second.rating == 1700
    assert second.themes == ("fork", "middlegame")
    assert second.source is PuzzleSource.LICHESS
    assert second.game_url is None
    assert second.opening_tags == ("Ruy_Lopez",)


def test_load_puzzle_corpus_allows_source_override() -> None:
    result = load_puzzle_corpus(FIXTURE, source=PuzzleSource.CUSTOM)

    assert {record.source for record in result.puzzles} == {PuzzleSource.CUSTOM}
    assert {record.source for record in result.rejected} == {PuzzleSource.CUSTOM}


def test_load_puzzle_corpus_rejects_invalid_explicit_source_string() -> None:
    with pytest.raises(ValueError, match="invalid puzzle source"):
        load_puzzle_corpus(FIXTURE, source="bogus")


def test_load_puzzle_corpus_accepts_utf8_bom_header_exports(tmp_path: Path) -> None:
    bom_fixture = tmp_path / "lichess_bom_sample.csv"
    bom_fixture.write_text("\ufeff" + FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")

    result = load_puzzle_corpus(bom_fixture)

    assert len(result.puzzles) == 2
    assert [record.puzzle_id for record in result.puzzles] == ["good-start", "good-fen"]


def test_load_puzzle_corpus_rejects_bad_rows_cleanly() -> None:
    result = load_puzzle_corpus(FIXTURE)

    assert [(record.puzzle_id, record.kind) for record in result.rejected] == [
        ("bad-fen", PuzzleRejectionKind.MALFORMED_FEN),
        ("empty-line", PuzzleRejectionKind.EMPTY_SOLUTION_LINE),
        ("illegal-line", PuzzleRejectionKind.ILLEGAL_SOLUTION_SEQUENCE),
    ]
    assert "malformed FEN" in result.rejected[0].reason
    assert result.rejected[1].reason == "solution line is empty"
    assert result.rejected[2].reason == "illegal solution move e2e5"


def test_summarize_puzzle_corpus_counts_accepted_rejected_plies_and_themes() -> None:
    summary = summarize_puzzle_corpus(load_puzzle_corpus(FIXTURE))

    assert summary.accepted_puzzles == 2
    assert summary.rejected_puzzles == 3
    assert summary.total_solution_plies == 6
    assert summary.theme_frequencies == {
        "fork": 2,
        "middlegame": 1,
        "short": 1,
    }
    assert summary.puzzles_by_source == {PuzzleSource.LICHESS: 2}
    assert summary.rejections_by_kind == {
        PuzzleRejectionKind.MALFORMED_FEN: 1,
        PuzzleRejectionKind.EMPTY_SOLUTION_LINE: 1,
        PuzzleRejectionKind.ILLEGAL_SOLUTION_SEQUENCE: 1,
    }
