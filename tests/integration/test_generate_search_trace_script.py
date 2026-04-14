import importlib.util
import subprocess
import sys
from pathlib import Path

import chess
import chess.engine
import pytest

from neuralchessengine.data.search_trace import (
    SearchBranch,
    SearchSnapshot,
    SearchTraceRecord,
    load_search_trace_records,
)
from neuralchessengine.data.uci_search_trace import FakeUciEngineForTests

ROOT = Path(__file__).resolve().parents[2]


def test_generate_search_trace_script_help_exits_zero() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/generate_search_trace.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "UCI" in completed.stdout or "budget" in completed.stdout.lower()


def test_generate_search_trace_script_help_documents_tb_corpus() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/generate_search_trace.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--tb-corpus" in completed.stdout


def test_generate_search_trace_main_applies_tb_corpus_enrichment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise `--tb-corpus` in `main()` without running UCI analysis."""
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location("_generate_search_trace", ROOT / "scripts/generate_search_trace.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    corpus = ROOT / "tests/fixtures/endgames/tablebase_sample.csv"
    fen = "4k3/8/8/8/8/8/4K3/7R w - - 99 1"
    stub = SearchTraceRecord(
        fen=fen,
        snapshots=(SearchSnapshot(budget=1, ranked_moves=("h1h8",)),),
        branches=(
            SearchBranch(move="h1h8", reply_move="e8e7", wdl=(1 / 3, 1 / 3, 1 / 3), hazard=0.0),
            SearchBranch(move="h1a1", reply_move="e8e7", wdl=(1 / 3, 1 / 3, 1 / 3), hazard=0.0),
        ),
        wdl=(0.0, 0.0, 0.0),
        mate_distance=(0.0,) * 6,
        conversion=(0.0,) * 4,
        move_quality=(0.0,) * 8,
        collapse=(0.0,) * 4,
    )

    monkeypatch.setattr(mod, "generate_trace_records_for_positions", lambda *_a, **_k: [stub])

    class _DummyEngine:
        def quit(self) -> None:
            return None

    def _fake_popen(cls: type, _command: str, *, debug: bool = False) -> _DummyEngine:
        return _DummyEngine()

    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", classmethod(_fake_popen))

    inp = tmp_path / "positions.fen"
    inp.write_text(fen + "\n", encoding="utf-8")
    out = tmp_path / "trace.jsonl"
    argv = [
        "--engine",
        "/nonexistent/fake-engine",
        "--budgets",
        "1",
        "--input",
        str(inp),
        "--output",
        str(out),
        "--tb-corpus",
        str(corpus),
    ]
    assert mod.main(argv) == 0
    loaded = load_search_trace_records(out)
    assert len(loaded) == 1
    assert loaded[0].tb_wdl == "win"
    assert loaded[0].tb_dtm == 1
    assert loaded[0].tb_dtz == 1


def _uci_moves(*parts: str) -> list[chess.Move]:
    return [chess.Move.from_uci(p) for p in parts]


def _assert_non_placeholder_distribution(values: tuple[float, ...], width: int) -> None:
    assert len(values) == width
    assert any(value != 0.0 for value in values)
    assert sum(values) == pytest.approx(1.0)


def test_generate_search_trace_main_writes_enriched_jsonl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise `main()` with a fake UCI engine (no external binary)."""
    root = chess.Board().epd()
    b1 = chess.Board()
    b1.push_uci("e2e4")
    b1.push_uci("a7a5")
    epd_e4 = b1.epd()
    b2 = chess.Board()
    b2.push_uci("d2d4")
    b2.push_uci("a7a5")
    epd_d4 = b2.epd()

    pv1 = [
        {
            "pv": _uci_moves("e2e4", "c7c5"),
            "multipv": 1,
            "score": chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE),
        },
        {
            "pv": _uci_moves("d2d4", "g8f6"),
            "multipv": 2,
            "score": chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE),
        },
    ]
    pv2 = [
        {
            "pv": _uci_moves("e2e4", "e7e5", "g1f3"),
            "multipv": 1,
            "score": chess.engine.PovScore(chess.engine.Cp(35), chess.WHITE),
        },
        {
            "pv": _uci_moves("d2d4", "d7d5", "c1f4"),
            "multipv": 2,
            "score": chess.engine.PovScore(chess.engine.Cp(10), chess.WHITE),
        },
    ]
    branch = [
        {
            "pv": _uci_moves("g1f3", "b8c6"),
            "multipv": 1,
            "wdl": chess.engine.PovWdl(chess.engine.Wdl(400, 400, 200), chess.BLACK),
        },
        {
            "pv": _uci_moves("f1c4", "g8f6"),
            "multipv": 2,
            "score": chess.engine.PovScore(chess.engine.Cp(5), chess.BLACK),
        },
    ]
    responses = {
        (1, 2, root): pv1,
        (2, 2, root): pv2,
        (2, 2, epd_e4): branch,
        (2, 2, epd_d4): branch,
    }
    fake = FakeUciEngineForTests(responses)

    def _fake_popen(cls: type, _command: str, *, debug: bool = False) -> FakeUciEngineForTests:
        return fake

    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", classmethod(_fake_popen))

    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location("_generate_search_trace", ROOT / "scripts/generate_search_trace.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    inp = tmp_path / "positions.fen"
    inp.write_text(chess.Board().fen() + "\n", encoding="utf-8")
    out = tmp_path / "trace.jsonl"
    argv = [
        "--engine",
        "/nonexistent/fake-engine",
        "--budgets",
        "1,2",
        "--input",
        str(inp),
        "--output",
        str(out),
        "--multipv",
        "2",
        "--budget-mode",
        "depth",
    ]
    monkeypatch.setattr(sys, "argv", ["generate_search_trace.py", *argv])
    assert mod.main(argv) == 0
    records = load_search_trace_records(out)
    assert len(records) == 1
    record = records[0]
    _assert_non_placeholder_distribution(record.wdl, 3)
    _assert_non_placeholder_distribution(record.mate_distance, 6)
    _assert_non_placeholder_distribution(record.conversion, 4)
    _assert_non_placeholder_distribution(record.move_quality, 8)
    _assert_non_placeholder_distribution(record.collapse, 4)
    assert len(record.branches) == 2
    for branch in record.branches:
        assert branch.wdl != (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        assert sum(branch.wdl) == pytest.approx(1.0)
        assert branch.hazard > 0.0
