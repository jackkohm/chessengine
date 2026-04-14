"""Label enrichment for UCI search traces (engine-derived + bounded heuristics)."""

import chess
import chess.engine
import pytest

from neuralchessengine.data.uci_search_trace import (
    FakeUciEngineForTests,
    branch_wdl_and_hazard_from_analyse,
    build_enriched_search_trace_record,
    capture_snapshots_uci,
    collapse_distribution_from_snapshots,
    conversion_distribution_from_pov_score,
    mate_distance_distribution_from_pov_score,
    move_quality_distribution_from_deepest_infos,
    record_wdl_from_best_info,
)


def _mv(*uci: str) -> list[chess.Move]:
    return [chess.Move.from_uci(u) for u in uci]


def test_record_wdl_prefers_engine_wdl_tuple() -> None:
    board = chess.Board()
    wdl = chess.engine.PovWdl(chess.engine.Wdl(600, 300, 100), board.turn)
    info = {"pv": _mv("e2e4", "e7e5"), "multipv": 1, "wdl": wdl}
    w = record_wdl_from_best_info(info, board)
    assert w == pytest.approx((0.6, 0.3, 0.1))


def test_record_wdl_falls_back_to_score_wdl() -> None:
    board = chess.Board()
    score = chess.engine.PovScore(chess.engine.Cp(120), board.turn)
    info = {"pv": _mv("e2e4"), "multipv": 1, "score": score}
    w = record_wdl_from_best_info(info, board)
    assert sum(w) == pytest.approx(1.0)
    assert w[0] > w[2]


def test_mate_distance_peaks_on_mate_bin() -> None:
    board = chess.Board()
    score = chess.engine.PovScore(chess.engine.Mate(3), board.turn)
    dist = mate_distance_distribution_from_pov_score(score, board)
    assert sum(dist) == pytest.approx(1.0)
    assert max(dist) == dist[2]


def test_conversion_non_uniform_for_large_cp_advantage() -> None:
    board = chess.Board()
    score = chess.engine.PovScore(chess.engine.Cp(450), board.turn)
    c = conversion_distribution_from_pov_score(score, board)
    assert sum(c) == pytest.approx(1.0)
    assert c[-1] > c[0]


def test_move_quality_increases_with_multipv_gap() -> None:
    board = chess.Board()
    shallow = [
        {"pv": _mv("e2e4", "e7e5"), "multipv": 1, "score": chess.engine.PovScore(chess.engine.Cp(20), board.turn)},
        {"pv": _mv("d2d4", "d7d5"), "multipv": 2, "score": chess.engine.PovScore(chess.engine.Cp(15), board.turn)},
    ]
    wide = [
        {"pv": _mv("e2e4", "e7e5"), "multipv": 1, "score": chess.engine.PovScore(chess.engine.Cp(80), board.turn)},
        {"pv": _mv("d2d4", "d7d5"), "multipv": 2, "score": chess.engine.PovScore(chess.engine.Cp(10), board.turn)},
    ]
    q_shallow = move_quality_distribution_from_deepest_infos(shallow, board)
    q_wide = move_quality_distribution_from_deepest_infos(wide, board)
    assert sum(q_shallow) == pytest.approx(1.0)
    assert sum(q_wide) == pytest.approx(1.0)
    assert max(range(8), key=lambda i: q_wide[i]) > max(range(8), key=lambda i: q_shallow[i])


def test_collapse_rises_when_root_best_move_flips() -> None:
    from neuralchessengine.data.search_trace import SearchSnapshot

    stable = (
        SearchSnapshot(1, ("e2e4",), ()),
        SearchSnapshot(2, ("e2e4",), ()),
    )
    churny = (
        SearchSnapshot(1, ("d2d4",), ()),
        SearchSnapshot(2, ("e2e4",), ()),
    )
    c_stable = collapse_distribution_from_snapshots(stable)
    c_churn = collapse_distribution_from_snapshots(churny)
    assert sum(c_stable) == pytest.approx(1.0)
    assert max(range(4), key=lambda i: c_churn[i]) >= max(range(4), key=lambda i: c_stable[i])


def test_branch_wdl_and_hazard_from_analyse() -> None:
    board = chess.Board()
    wdl = chess.engine.PovWdl(chess.engine.Wdl(200, 500, 300), board.turn)
    infos = [
        {"pv": _mv("e2e4"), "multipv": 1, "wdl": wdl},
        {"pv": _mv("d2d4"), "multipv": 2, "score": chess.engine.PovScore(chess.engine.Cp(-10), board.turn)},
    ]
    bw, haz = branch_wdl_and_hazard_from_analyse(infos, board)
    assert sum(bw) == pytest.approx(1.0)
    assert 0.0 <= haz <= 1.0


def test_build_enriched_search_trace_record_uses_capture_not_placeholders(
    mock_engine_responses_extended: dict[tuple, list[dict]],
) -> None:
    """Integration-style unit test: enriched labels differ from legacy all-zero vectors."""
    engine = FakeUciEngineForTests(mock_engine_responses_extended)
    fen = chess.Board().fen()
    board = chess.Board(fen)

    capture = capture_snapshots_uci(board, [1, 2], engine, multipv=2, limit_mode="depth")
    record = build_enriched_search_trace_record(
        fen,
        capture,
        engine,
        budgets=(1, 2),
        limit_mode="depth",
        multipv=2,
        num_branches=2,
    )
    assert record.wdl != (0.0, 0.0, 0.0)
    assert any(x != 0.0 for x in record.mate_distance)
    assert any(x != 0.0 for x in record.conversion)
    assert any(x != 0.0 for x in record.move_quality)
    assert any(x != 0.0 for x in record.collapse)
    assert record.branches[0].wdl != (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    assert record.branches[0].hazard > 0.0


@pytest.fixture
def mock_engine_responses_extended() -> dict[tuple, list[dict]]:
    """Keys (budget, multipv, fen_epd) — root and child positions for branch analysis."""
    root = chess.Board().epd()
    b1 = chess.Board()
    b1.push_uci("e2e4")
    b1.push_uci("a7a5")
    epd_e4 = b1.epd()
    b2 = chess.Board()
    b2.push_uci("d2d4")
    b2.push_uci("a7a5")
    epd_d4 = b2.epd()
    pv_depth1 = [
        {
            "pv": _mv("e2e4", "c7c5"),
            "multipv": 1,
            "score": chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE),
        },
        {
            "pv": _mv("d2d4", "g8f6"),
            "multipv": 2,
            "score": chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE),
        },
    ]
    pv_depth2 = [
        {
            "pv": _mv("e2e4", "e7e5", "g1f3"),
            "multipv": 1,
            "score": chess.engine.PovScore(chess.engine.Cp(35), chess.WHITE),
        },
        {
            "pv": _mv("d2d4", "d7d5", "c1f4"),
            "multipv": 2,
            "score": chess.engine.PovScore(chess.engine.Cp(10), chess.WHITE),
        },
    ]
    branch_infos = [
        {
            "pv": _mv("g1f3", "b8c6"),
            "multipv": 1,
            "wdl": chess.engine.PovWdl(chess.engine.Wdl(400, 400, 200), chess.BLACK),
        },
        {
            "pv": _mv("f1c4", "g8f6"),
            "multipv": 2,
            "score": chess.engine.PovScore(chess.engine.Cp(5), chess.BLACK),
        },
    ]
    return {
        (1, 2, root): pv_depth1,
        (2, 2, root): pv_depth2,
        (2, 2, epd_e4): branch_infos,
        (2, 2, epd_d4): branch_infos,
    }
