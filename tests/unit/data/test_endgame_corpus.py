from pathlib import Path

from neuralchessengine.data.endgame_corpus import (
    EndgameRejectionKind,
    EndgameWDL,
    load_endgame_corpus,
    summarize_endgame_corpus,
)


FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "endgames" / "tablebase_sample.csv"


def test_load_endgame_corpus_parses_valid_rows() -> None:
    result = load_endgame_corpus(FIXTURE)

    assert len(result.positions) == 3

    first = result.positions[0]
    assert first.start_fen == "4k3/8/8/8/8/8/4K3/7R w - - 0 1"
    assert first.wdl is EndgameWDL.WIN
    assert first.dtm == 1
    assert first.dtz == 1
    assert first.source == "syzygy-manual"
    assert first.piece_count == 3

    second = result.positions[1]
    assert second.start_fen == "4k3/8/8/8/8/8/4K3/6QR w - - 0 1"
    assert second.wdl is EndgameWDL.DRAW
    assert second.dtm is None
    assert second.dtz == 0
    assert second.source == "gaviota-import"
    assert second.piece_count == 4

    third = result.positions[2]
    assert third.start_fen == "4k3/8/8/8/8/8/4K3/5BQR w - - 0 1"
    assert third.wdl is EndgameWDL.LOSS
    assert third.dtm == 7
    assert third.dtz is None
    assert third.source is None
    assert third.piece_count == 5


def test_load_endgame_corpus_rejects_unusable_rows_cleanly() -> None:
    result = load_endgame_corpus(FIXTURE)

    assert [(record.source, record.kind) for record in result.rejected] == [
        ("broken-export", EndgameRejectionKind.MALFORMED_FEN),
        ("opening-snapshot", EndgameRejectionKind.TOO_MANY_PIECES),
        ("unknown-label", EndgameRejectionKind.INVALID_WDL),
        ("bad-dtm", EndgameRejectionKind.INVALID_DTM),
        ("bad-dtz", EndgameRejectionKind.INVALID_DTZ),
    ]
    assert "malformed FEN" in result.rejected[0].reason
    assert "7 or fewer pieces" in result.rejected[1].reason
    assert "invalid WDL label" in result.rejected[2].reason
    assert "invalid DTM value" in result.rejected[3].reason
    assert "invalid DTZ value" in result.rejected[4].reason


def test_summarize_endgame_corpus_counts_results_and_piece_buckets() -> None:
    summary = summarize_endgame_corpus(load_endgame_corpus(FIXTURE))

    assert summary.accepted_positions == 3
    assert summary.rejected_positions == 5
    assert summary.result_frequencies == {
        EndgameWDL.WIN: 1,
        EndgameWDL.DRAW: 1,
        EndgameWDL.LOSS: 1,
    }
    assert summary.piece_count_frequencies == {
        3: 1,
        4: 1,
        5: 1,
    }
    assert summary.rejections_by_kind == {
        EndgameRejectionKind.MALFORMED_FEN: 1,
        EndgameRejectionKind.TOO_MANY_PIECES: 1,
        EndgameRejectionKind.INVALID_WDL: 1,
        EndgameRejectionKind.INVALID_DTM: 1,
        EndgameRejectionKind.INVALID_DTZ: 1,
    }
