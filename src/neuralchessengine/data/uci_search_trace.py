"""UCI engine search snapshots for `SearchTraceRecord` JSONL (no torch dependency)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import chess
import chess.engine

from neuralchessengine.data.search_trace import (
    SearchBranch,
    SearchSnapshot,
    SearchTraceRecord,
    dumps_search_trace_line,
)

LimitMode = Literal["depth", "nodes"]
InputFormat = Literal["auto", "fen_lines", "jsonl"]


def load_root_positions(path: Path, fmt: InputFormat = "auto") -> list[str]:
    """Load root FEN strings: one FEN per line, or JSONL with a `fen` field per line."""
    text = path.read_text(encoding="utf-8")
    resolved = fmt
    if resolved == "auto":
        resolved = "jsonl" if path.suffix.lower() == ".jsonl" else "fen_lines"

    fens: list[str] = []
    if resolved == "fen_lines":
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fens.append(stripped)
        return fens

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        fens.append(obj["fen"])
    return fens


def generate_trace_records_for_positions(
    fens: Sequence[str],
    budgets: Sequence[int],
    engine: chess.engine.SimpleEngine,
    *,
    multipv: int = 3,
    limit_mode: LimitMode = "depth",
    num_branches: int = 2,
) -> list[SearchTraceRecord]:
    return [
        generate_record_uci(
            fen,
            budgets,
            engine,
            multipv=multipv,
            limit_mode=limit_mode,
            num_branches=num_branches,
        )
        for fen in fens
    ]


def _uci(m: Any) -> str:
    return m.uci() if hasattr(m, "uci") else str(m)


def _normalize_analyse_result(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    return [raw]


def snapshot_from_analyse_lines(budget: int, info_list: list[dict[str, Any]]) -> SearchSnapshot:
    """Build a snapshot from python-chess `analyse` info dicts (multi-PV order)."""
    ranked: list[str] = []
    seen: set[str] = set()
    pv_lines: list[tuple[str, ...]] = []
    for info in info_list:
        pv = info.get("pv") or []
        if not pv:
            continue
        line = tuple(_uci(m) for m in pv)
        pv_lines.append(line)
        first = line[0]
        if first not in seen:
            seen.add(first)
            ranked.append(first)
    if not ranked:
        raise ValueError("engine analysis returned no principal variation lines")
    return SearchSnapshot(
        budget=budget,
        ranked_moves=tuple(ranked),
        principal_variations=tuple(pv_lines),
    )


def capture_snapshots_uci(
    board: chess.Board,
    budgets: Sequence[int],
    engine: chess.engine.SimpleEngine,
    *,
    multipv: int = 3,
    limit_mode: LimitMode = "depth",
) -> tuple[SearchSnapshot, ...]:
    """Run the engine at each budget and collect ranked root moves plus full PV lines."""
    if multipv < 1:
        raise ValueError("multipv must be at least 1")
    snapshots: list[SearchSnapshot] = []
    for budget in budgets:
        if limit_mode == "depth":
            limit = chess.engine.Limit(depth=budget)
        elif limit_mode == "nodes":
            limit = chess.engine.Limit(nodes=budget)
        else:
            raise ValueError(f"unknown limit_mode: {limit_mode!r}")
        raw = engine.analyse(board, limit, multipv=multipv)
        info_list = _normalize_analyse_result(raw)
        snapshots.append(snapshot_from_analyse_lines(budget, info_list))
    return tuple(snapshots)


def _deterministic_reply_uci(board: chess.Board, move_uci: str) -> str:
    move = chess.Move.from_uci(move_uci)
    child = board.copy(stack=False)
    child.push(move)
    replies = sorted((m.uci() for m in child.legal_moves), key=str)
    if not replies:
        raise ValueError(f"no legal replies after {move_uci} in {board.fen()}")
    return replies[0]


def placeholder_branches_from_position(fen: str, ranked_moves: Sequence[str], *, count: int = 2) -> tuple[SearchBranch, ...]:
    """Build minimal legal branch targets from the top ranked root moves (Stage 0 placeholders)."""
    board = chess.Board(fen)
    branches: list[SearchBranch] = []
    for uci in ranked_moves:
        if len(branches) >= count:
            break
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            continue
        if move not in board.legal_moves:
            continue
        reply = _deterministic_reply_uci(board, uci)
        branches.append(
            SearchBranch(
                move=uci,
                reply_move=reply,
                wdl=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
                hazard=0.0,
            )
        )
    if len(branches) < count:
        raise ValueError(
            f"need at least {count} distinct legal ranked moves for placeholder branches; got {len(branches)}"
        )
    return tuple(branches[:count])


def build_placeholder_search_trace_record(
    fen: str,
    snapshots: tuple[SearchSnapshot, ...],
    *,
    num_branches: int = 2,
) -> SearchTraceRecord:
    """Fill label fields with zeros and derive placeholder branches from the deepest snapshot."""
    if not snapshots:
        raise ValueError("snapshots must be non-empty")
    deepest = snapshots[-1]
    branches = placeholder_branches_from_position(fen, deepest.ranked_moves, count=num_branches)
    return SearchTraceRecord(
        fen=fen,
        snapshots=snapshots,
        branches=branches,
        wdl=(0.0, 0.0, 0.0),
        mate_distance=(0.0,) * 6,
        conversion=(0.0,) * 4,
        move_quality=(0.0,) * 8,
        collapse=(0.0,) * 4,
    )


def generate_record_uci(
    fen: str,
    budgets: Sequence[int],
    engine: chess.engine.SimpleEngine,
    *,
    multipv: int = 3,
    limit_mode: LimitMode = "depth",
    num_branches: int = 2,
) -> SearchTraceRecord:
    board = chess.Board(fen)
    snapshots = capture_snapshots_uci(
        board, budgets, engine, multipv=multipv, limit_mode=limit_mode
    )
    return build_placeholder_search_trace_record(fen, snapshots, num_branches=num_branches)


def write_search_trace_jsonl(
    path: Path | str,
    records: Sequence[SearchTraceRecord],
    *,
    append: bool = False,
) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with out.open(mode, encoding="utf-8") as handle:
        for record in records:
            handle.write(dumps_search_trace_line(record) + "\n")
