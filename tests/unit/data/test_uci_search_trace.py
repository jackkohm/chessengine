"""UCI search-trace generation with mocked engine responses (no external binary)."""

import chess
import pytest

from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.uci_search_trace import (
    build_placeholder_search_trace_record,
    capture_snapshots_uci,
    generate_record_uci,
    generate_trace_records_for_positions,
    load_root_positions,
    snapshot_from_analyse_lines,
    write_search_trace_jsonl,
)


def _mv(*uci: str) -> list[chess.Move]:
    return [chess.Move.from_uci(u) for u in uci]


class FakeUciEngine:
    """Minimal stub matching `SimpleEngine.analyse` return shape."""

    def __init__(self, responses: dict[tuple[int, int], list[dict]]) -> None:
        # key: (budget, multipv param) -> list of info dicts
        self._responses = responses
        self.calls: list[tuple[int, int, str]] = []

    def analyse(self, board: chess.Board, limit: object, *, multipv: int) -> list[dict] | dict:
        depth = getattr(limit, "depth", None)
        nodes = getattr(limit, "nodes", None)
        budget = depth if depth is not None else (nodes if nodes is not None else 0)
        self.calls.append((budget, multipv, board.fen()))
        return self._responses[(budget, multipv)]


def test_snapshot_from_analyse_lines_preserves_multipv_order_and_pvs() -> None:
    info_list = [
        {"pv": _mv("e2e4", "e7e5", "g1f3"), "multipv": 1},
        {"pv": _mv("d2d4", "d7d5"), "multipv": 2},
    ]
    snap = snapshot_from_analyse_lines(3, info_list)
    assert snap.budget == 3
    assert snap.ranked_moves == ("e2e4", "d2d4")
    assert snap.principal_variations == (
        ("e2e4", "e7e5", "g1f3"),
        ("d2d4", "d7d5"),
    )


def test_capture_snapshots_uci_multi_budget(mock_engine_responses) -> None:
    engine = FakeUciEngine(mock_engine_responses)
    board = chess.Board()
    cap = capture_snapshots_uci(board, [1, 2], engine, multipv=2, limit_mode="depth")
    snaps = cap.snapshots
    assert len(snaps) == 2
    assert snaps[0].budget == 1
    assert snaps[1].budget == 2
    assert snaps[0].ranked_moves[0] == "e2e4"
    assert len(engine.calls) == 2


def test_build_placeholder_search_trace_record_uses_deepest_ranked_moves() -> None:
    from neuralchessengine.data.search_trace import SearchSnapshot

    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    snapshots = (
        SearchSnapshot(1, ("e7e5", "c7c5"), ()),
        SearchSnapshot(2, ("c7c5", "e7e5", "g8f6"), ()),
    )
    record = build_placeholder_search_trace_record(fen, snapshots, num_branches=2)
    assert len(record.branches) == 2
    assert {record.branches[0].move, record.branches[1].move} == {"c7c5", "e7e5"}


def test_generate_record_uci_end_to_end(mock_engine_responses) -> None:
    engine = FakeUciEngine(mock_engine_responses)
    fen = chess.Board().fen()
    record = generate_record_uci(fen, [1, 2], engine, multipv=2, limit_mode="depth")
    assert record.fen == fen
    assert len(record.snapshots) == 2
    assert record.snapshots[0].principal_variations


def test_generate_trace_records_for_positions_round_trip_jsonl(mock_engine_responses, tmp_path) -> None:
    engine = FakeUciEngine(mock_engine_responses)
    out = tmp_path / "trace.jsonl"
    records = generate_trace_records_for_positions(
        [chess.Board().fen()],
        [1, 2],
        engine,
        multipv=2,
        limit_mode="depth",
    )
    write_search_trace_jsonl(out, records)
    loaded = load_search_trace_records(out)
    assert len(loaded) == 1
    assert loaded[0].snapshots[0].principal_variations


def test_load_root_positions_fen_and_jsonl(tmp_path) -> None:
    fen_file = tmp_path / "p.fen"
    fen_file.write_text("# comment\nrnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n", encoding="utf-8")
    assert len(load_root_positions(fen_file, "fen_lines")) == 1

    jl = tmp_path / "p.jsonl"
    jl.write_text('{"fen": "8/8/8/8/8/8/8/k6K w - - 0 1"}\n', encoding="utf-8")
    assert load_root_positions(jl, "jsonl")[0] == "8/8/8/8/8/8/8/k6K w - - 0 1"


@pytest.fixture
def mock_engine_responses() -> dict[tuple[int, int], list[dict]]:
    pv_depth1 = [
        {"pv": _mv("e2e4", "c7c5"), "multipv": 1},
        {"pv": _mv("d2d4", "g8f6"), "multipv": 2},
    ]
    pv_depth2 = [
        {"pv": _mv("e2e4", "e7e5", "g1f3"), "multipv": 1},
        {"pv": _mv("d2d4", "d7d5", "c1f4"), "multipv": 2},
    ]
    return {
        (1, 2): pv_depth1,
        (2, 2): pv_depth2,
    }
