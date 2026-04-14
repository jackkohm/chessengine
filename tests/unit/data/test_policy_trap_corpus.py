from pathlib import Path

import chess
import pytest

from neuralchessengine.data.policy_trap_corpus import (
    PolicyTrapRejectionKind,
    load_policy_trap_corpus,
    summarize_policy_trap_corpus,
)


FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "policy_traps" / "sample.csv"


def test_load_policy_trap_corpus_parses_accepted_rows() -> None:
    result = load_policy_trap_corpus(FIXTURE)

    assert len(result.records) == 2

    first = result.records[0]
    assert first.root_fen == chess.STARTING_FEN
    assert first.trap_move_uci == "e2e4"
    assert first.safe_move_uci == "d2d4"
    assert first.refutation_move_uci == "e7e5"
    assert first.source == "program"
    assert first.themes == ("fork", "tactic")

    second = result.records[1]
    assert second.root_fen == (
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    )
    assert second.trap_move_uci == "f1b5"
    assert second.safe_move_uci == "g2g3"
    assert second.refutation_move_uci == "a7a6"
    assert second.source == "lichess"
    assert second.themes == ("opening-line",)


def test_load_policy_trap_corpus_rejects_bad_rows_with_kinds() -> None:
    result = load_policy_trap_corpus(FIXTURE)

    assert [(r.kind, r.index) for r in result.rejected] == [
        (PolicyTrapRejectionKind.MALFORMED_FEN, 3),
        (PolicyTrapRejectionKind.MALFORMED_ROW, 4),
        (PolicyTrapRejectionKind.ILLEGAL_TRAP_AT_ROOT, 5),
        (PolicyTrapRejectionKind.ILLEGAL_SAFE_AT_ROOT, 6),
        (PolicyTrapRejectionKind.ILLEGAL_REFUTATION_AFTER_TRAP, 7),
    ]


def test_load_policy_trap_corpus_accepts_utf8_bom(tmp_path: Path) -> None:
    bom = tmp_path / "bom.csv"
    bom.write_text("\ufeff" + FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")

    result = load_policy_trap_corpus(bom)
    assert len(result.records) == 2


def test_summarize_policy_trap_corpus_counts_and_frequencies() -> None:
    summary = summarize_policy_trap_corpus(load_policy_trap_corpus(FIXTURE))

    assert summary.accepted_records == 2
    assert summary.rejected_records == 5
    assert summary.source_frequencies == {"lichess": 1, "program": 1}
    assert summary.theme_frequencies == {
        "fork": 1,
        "tactic": 1,
        "opening-line": 1,
    }
    assert summary.rejections_by_kind == {
        PolicyTrapRejectionKind.MALFORMED_FEN: 1,
        PolicyTrapRejectionKind.MALFORMED_ROW: 1,
        PolicyTrapRejectionKind.ILLEGAL_TRAP_AT_ROOT: 1,
        PolicyTrapRejectionKind.ILLEGAL_SAFE_AT_ROOT: 1,
        PolicyTrapRejectionKind.ILLEGAL_REFUTATION_AFTER_TRAP: 1,
    }


def test_load_policy_trap_corpus_missing_header_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad_header.csv"
    path.write_text("FEN,SafeMove\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required columns"):
        load_policy_trap_corpus(path)
