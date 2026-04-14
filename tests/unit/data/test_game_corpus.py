from pathlib import Path

import chess

from neuralchessengine.data.game_corpus import (
    GameCorpusLoadResult,
    GameSource,
    RejectionKind,
    load_game_corpus,
    summarize_game_corpus,
)


def test_load_game_corpus_parses_human_fixture_with_default_start_position() -> None:
    result = load_game_corpus(Path("tests/fixtures/pgn/human_games.pgn"))

    assert len(result.games) == 1
    assert result.rejected == ()

    record = result.games[0]
    assert record.source is GameSource.HUMAN
    assert record.history.start_fen == chess.STARTING_FEN
    assert record.history.moves == ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6")
    assert record.result == "1-0"
    assert record.plies_count == 6
    assert record.headers.event == "Club Championship"
    assert record.headers.site == "Local Club"
    assert record.headers.white == "Alice"
    assert record.headers.black == "Bob"
    assert record.headers.white_elo == 1842
    assert record.headers.black_elo == 1765
    assert record.headers.opening == "Ruy Lopez"
    assert record.headers.time_control == "600+5"


def test_load_game_corpus_parses_engine_fixture_with_custom_start_fen() -> None:
    result = load_game_corpus(Path("tests/fixtures/pgn/engine_games.pgn"))

    assert len(result.games) == 1
    assert result.rejected == ()

    record = result.games[0]
    assert record.source is GameSource.ENGINE
    assert record.history.start_fen == "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    assert record.history.moves == ("f1b5", "a7a6", "b5a4", "g8f6")
    assert record.result == "1/2-1/2"
    assert record.plies_count == 4
    assert record.headers.event == "Engine Match"
    assert record.headers.white == "EngineAlpha"
    assert record.headers.black == "EngineBeta"
    assert record.headers.white_elo == 3200
    assert record.headers.black_elo == 3200


def test_load_game_corpus_allows_callers_to_override_source_labels() -> None:
    result = load_game_corpus(Path("tests/fixtures/pgn/human_games.pgn"), source=GameSource.SELFPLAY)

    assert result.games[0].source is GameSource.SELFPLAY


def test_load_game_corpus_rejects_malformed_illegal_and_zero_move_games() -> None:
    result = load_game_corpus(Path("tests/fixtures/pgn/invalid_games.pgn"))

    assert result.games == ()
    assert [rejection.kind for rejection in result.rejected] == [
        RejectionKind.MALFORMED_PGN,
        RejectionKind.ILLEGAL_MOVE_SEQUENCE,
        RejectionKind.ZERO_MOVE_GAME,
    ]
    assert "not-a-fen" in result.rejected[0].reason
    assert "illegal san" in result.rejected[1].reason
    assert result.rejected[2].reason == "game has no moves"


def test_summarize_game_corpus_counts_sources_results_and_plies() -> None:
    human_result = load_game_corpus(Path("tests/fixtures/pgn/human_games.pgn"))
    engine_result = load_game_corpus(Path("tests/fixtures/pgn/engine_games.pgn"))

    summary = summarize_game_corpus(
        GameCorpusLoadResult(
            games=human_result.games + engine_result.games,
            rejected=human_result.rejected + engine_result.rejected,
        )
    )

    assert summary.total_games == 2
    assert summary.rejected_games == 0
    assert summary.total_plies == 10
    assert summary.games_by_source == {
        GameSource.HUMAN: 1,
        GameSource.ENGINE: 1,
    }
    assert summary.games_by_result == {
        "1-0": 1,
        "1/2-1/2": 1,
    }
