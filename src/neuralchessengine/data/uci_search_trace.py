"""UCI engine search snapshots for `SearchTraceRecord` JSONL (no torch dependency)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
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

# Categorical label widths (must stay aligned with `ModelConfig` / training heads).
MATE_DISTANCE_BINS = 6
CONVERSION_BINS = 4
MOVE_QUALITY_BINS = 8
COLLAPSE_BINS = 4

# Bounded follow-up analysis for branch positions (Stage 0 cap).
_BRANCH_DEPTH_CAP = 8
_BRANCH_NODES_CAP = 50_000


@dataclass(frozen=True)
class UciCapture:
    """Root-position snapshots plus raw `analyse` info dicts for label extraction."""

    snapshots: tuple[SearchSnapshot, ...]
    analyse_by_budget: tuple[tuple[dict[str, Any], ...], ...]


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
) -> UciCapture:
    """Run the engine at each budget and collect snapshots plus raw info dicts for labels."""
    if multipv < 1:
        raise ValueError("multipv must be at least 1")
    snapshots: list[SearchSnapshot] = []
    raw_rows: list[tuple[dict[str, Any], ...]] = []
    for budget in budgets:
        if limit_mode == "depth":
            limit = chess.engine.Limit(depth=budget)
        elif limit_mode == "nodes":
            limit = chess.engine.Limit(nodes=budget)
        else:
            raise ValueError(f"unknown limit_mode: {limit_mode!r}")
        raw = engine.analyse(board, limit, multipv=multipv)
        info_list = _normalize_analyse_result(raw)
        raw_rows.append(tuple(info_list))
        snapshots.append(snapshot_from_analyse_lines(budget, info_list))
    return UciCapture(snapshots=tuple(snapshots), analyse_by_budget=tuple(raw_rows))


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
    """Legacy helper: zero label vectors; branches only from ranked moves (tests / baselines)."""
    if not snapshots:
        raise ValueError("snapshots must be non-empty")
    deepest = snapshots[-1]
    branches = placeholder_branches_from_position(fen, deepest.ranked_moves, count=num_branches)
    return SearchTraceRecord(
        fen=fen,
        snapshots=snapshots,
        branches=branches,
        wdl=(0.0, 0.0, 0.0),
        mate_distance=(0.0,) * MATE_DISTANCE_BINS,
        conversion=(0.0,) * CONVERSION_BINS,
        move_quality=(0.0,) * MOVE_QUALITY_BINS,
        collapse=(0.0,) * COLLAPSE_BINS,
    )


def _best_info_with_pv(info_list: Sequence[dict[str, Any]]) -> dict[str, Any]:
    for info in info_list:
        if info.get("pv"):
            return info
    raise ValueError("engine analysis returned no info with a principal variation")


def _pov_wdl_tuple(wdl: chess.engine.PovWdl, board: chess.Board) -> tuple[float, float, float]:
    side = wdl.pov(board.turn)
    total = float(side.wins + side.draws + side.losses)
    if total <= 0:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (side.wins / total, side.draws / total, side.losses / total)


def record_wdl_from_best_info(info: dict[str, Any], board: chess.Board) -> tuple[float, float, float]:
    """Root W/D/L for the side to move: prefer engine `wdl`, else derive from `score` via python-chess WDL model."""
    raw = info.get("wdl")
    if raw is not None:
        if isinstance(raw, chess.engine.PovWdl):
            return _pov_wdl_tuple(raw, board)
        if isinstance(raw, (tuple, list)) and len(raw) == 3:
            total = float(sum(int(x) for x in raw))
            if total <= 0:
                return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
            return (int(raw[0]) / total, int(raw[1]) / total, int(raw[2]) / total)
    score = info.get("score")
    if isinstance(score, chess.engine.PovScore):
        w = score.pov(board.turn)
        if w.is_mate():
            return (1.0, 0.0, 0.0) if w.mate() > 0 else (0.0, 0.0, 1.0)
        wdl = w.wdl()
        return (wdl.wins / 1000.0, wdl.draws / 1000.0, wdl.losses / 1000.0)
    return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


def mate_distance_distribution_from_pov_score(score: chess.engine.PovScore, board: chess.Board) -> tuple[float, ...]:
    """Map mate distance bands to a soft 6-way distribution (non-mate mass in bin 0)."""
    rel = score.pov(board.turn)
    out = [0.0] * MATE_DISTANCE_BINS
    if not rel.is_mate():
        out[0] = 1.0
        return tuple(out)
    dist = abs(rel.mate() or 0)
    if dist <= 2:
        idx = 1
    elif dist <= 5:
        idx = 2
    elif dist <= 10:
        idx = 3
    elif dist <= 20:
        idx = 4
    else:
        idx = 5
    out[idx] = 1.0
    return tuple(out)


def conversion_distribution_from_pov_score(score: chess.engine.PovScore, board: chess.Board) -> tuple[float, ...]:
    """Heuristic 'conversion pressure' from |eval| for the side to move (4 bins, one-hot)."""
    rel = score.pov(board.turn)
    out = [0.0] * CONVERSION_BINS
    if rel.is_mate():
        out[3] = 1.0
        return tuple(out)
    cp = abs(rel.score())
    if cp < 40:
        out[0] = 1.0
    elif cp < 120:
        out[1] = 1.0
    elif cp < 250:
        out[2] = 1.0
    else:
        out[3] = 1.0
    return tuple(out)


def move_quality_distribution_from_deepest_infos(
    deepest_infos: Sequence[dict[str, Any]],
    board: chess.Board,
) -> tuple[float, ...]:
    """Heuristic clarity of the best root move: multi-PV centipawn separation (8 bins, one-hot)."""
    scored: list[tuple[int, chess.engine.PovScore]] = []
    for info in deepest_infos:
        pv = info.get("pv") or []
        sc = info.get("score")
        if len(pv) >= 1 and isinstance(sc, chess.engine.PovScore):
            cp = sc.pov(board.turn)
            if cp.is_mate():
                scored.append((10_000, sc))
            else:
                scored.append((abs(cp.score()), sc))
    if len(scored) < 2:
        out = [0.0] * MOVE_QUALITY_BINS
        out[MOVE_QUALITY_BINS // 2] = 1.0
        return tuple(out)
    scored.sort(key=lambda t: t[0], reverse=True)
    gap = scored[0][0] - scored[1][0]
    # Buckets widen with gap — larger gap => higher bin (clearer best move).
    thresholds = (8, 16, 28, 45, 70, 110, 180)
    idx = sum(1 for t in thresholds if gap > t)
    idx = min(MOVE_QUALITY_BINS - 1, idx)
    out = [0.0] * MOVE_QUALITY_BINS
    out[idx] = 1.0
    return tuple(out)


def collapse_distribution_from_snapshots(snapshots: Sequence[SearchSnapshot]) -> tuple[float, ...]:
    """Heuristic search 'collapse': how often the root best move changes across budgets (4 bins, one-hot)."""
    if len(snapshots) < 2:
        out = [0.0] * COLLAPSE_BINS
        out[0] = 1.0
        return tuple(out)
    tops = [s.ranked_moves[0] for s in snapshots if s.ranked_moves]
    if len(tops) < 2:
        out = [0.0] * COLLAPSE_BINS
        out[0] = 1.0
        return tuple(out)
    churn = sum(1 for a, b in zip(tops, tops[1:]) if a != b) / float(len(tops) - 1)
    idx = min(COLLAPSE_BINS - 1, int(churn * COLLAPSE_BINS))
    out = [0.0] * COLLAPSE_BINS
    out[idx] = 1.0
    return tuple(out)


def _entropy_norm_wdl(w: tuple[float, float, float]) -> float:
    safe = tuple(max(x, 1e-9) for x in w)
    h = -sum(p * math.log(p) for p in safe)
    return h / math.log(3.0)


def _cp_gap_norm_multipv(infos: Sequence[dict[str, Any]], board: chess.Board) -> float:
    cps: list[int] = []
    for info in infos:
        pv = info.get("pv") or []
        sc = info.get("score")
        if len(pv) < 1 or not isinstance(sc, chess.engine.PovScore):
            continue
        rel = sc.pov(board.turn)
        if rel.is_mate():
            cps.append(10_000 if (rel.mate() or 0) > 0 else -10_000)
        else:
            cps.append(rel.score())
    if len(cps) < 2:
        return 0.0
    cps.sort(reverse=True)
    gap = abs(cps[0] - cps[1])
    return min(1.0, gap / 400.0)


def branch_wdl_and_hazard_from_analyse(
    infos: Sequence[dict[str, Any]],
    board: chess.Board,
) -> tuple[tuple[float, float, float], float]:
    """Branch leaf W/D/L plus hazard = tension between eval uncertainty and multi-PV disagreement."""
    best = _best_info_with_pv(list(infos))
    wdl = record_wdl_from_best_info(best, board)
    ent = _entropy_norm_wdl(wdl)
    gap = _cp_gap_norm_multipv(infos, board)
    hazard = max(0.0, min(1.0, 0.5 * ent + 0.5 * gap))
    return wdl, hazard


def _branch_analysis_limit(max_budget: int, limit_mode: LimitMode) -> chess.engine.Limit:
    if limit_mode == "depth":
        d = min(_BRANCH_DEPTH_CAP, max_budget)
        return chess.engine.Limit(depth=max(1, d))
    n = min(_BRANCH_NODES_CAP, max_budget)
    return chess.engine.Limit(nodes=max(1, n))


def _enriched_branches(
    fen: str,
    ranked_moves: Sequence[str],
    engine: chess.engine.SimpleEngine,
    *,
    count: int,
    multipv: int,
    max_budget: int,
    limit_mode: LimitMode,
) -> tuple[SearchBranch, ...]:
    board = chess.Board(fen)
    branches: list[SearchBranch] = []
    limit = _branch_analysis_limit(max_budget, limit_mode)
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
        leaf = board.copy(stack=False)
        leaf.push(move)
        leaf.push_uci(reply)
        raw = engine.analyse(leaf, limit, multipv=multipv)
        infos = _normalize_analyse_result(raw)
        wdl, hazard = branch_wdl_and_hazard_from_analyse(infos, leaf)
        branches.append(SearchBranch(move=uci, reply_move=reply, wdl=wdl, hazard=hazard))
    if len(branches) < count:
        raise ValueError(f"need at least {count} distinct legal ranked moves for branches; got {len(branches)}")
    return tuple(branches[:count])


def _fallback_mate_distance_from_wdl(_wdl: tuple[float, float, float]) -> tuple[float, ...]:
    """No mate score in UCI info: treat as non-mate annotation (mass in bin 0)."""
    out = [0.0] * MATE_DISTANCE_BINS
    out[0] = 1.0
    return tuple(out)


def _fallback_conversion_from_wdl(wdl: tuple[float, float, float]) -> tuple[float, ...]:
    """When `score` is absent, map win/loss margin to coarse conversion bins (one-hot)."""
    win, _dr, loss = wdl
    margin = win - loss
    out = [0.0] * CONVERSION_BINS
    if margin < -0.15:
        out[0] = 1.0
    elif margin < 0.15:
        out[1] = 1.0
    elif margin < 0.4:
        out[2] = 1.0
    else:
        out[3] = 1.0
    return tuple(out)


def build_enriched_search_trace_record(
    fen: str,
    capture: UciCapture,
    engine: chess.engine.SimpleEngine,
    *,
    budgets: Sequence[int],
    limit_mode: LimitMode,
    multipv: int,
    num_branches: int = 2,
) -> SearchTraceRecord:
    """Fill `SearchTraceRecord` labels from engine info + explicit bounded heuristics."""
    board = chess.Board(fen)
    deepest_infos = list(capture.analyse_by_budget[-1])
    best = _best_info_with_pv(deepest_infos)
    score = best.get("score")
    wdl = record_wdl_from_best_info(best, board)
    if isinstance(score, chess.engine.PovScore):
        mate_distance = mate_distance_distribution_from_pov_score(score, board)
        conversion = conversion_distribution_from_pov_score(score, board)
    else:
        mate_distance = _fallback_mate_distance_from_wdl(wdl)
        conversion = _fallback_conversion_from_wdl(wdl)
    move_quality = move_quality_distribution_from_deepest_infos(deepest_infos, board)
    collapse = collapse_distribution_from_snapshots(capture.snapshots)
    max_budget = max(budgets)
    branches = _enriched_branches(
        fen,
        capture.snapshots[-1].ranked_moves,
        engine,
        count=num_branches,
        multipv=multipv,
        max_budget=max_budget,
        limit_mode=limit_mode,
    )
    return SearchTraceRecord(
        fen=fen,
        snapshots=capture.snapshots,
        branches=branches,
        wdl=wdl,
        mate_distance=mate_distance,
        conversion=conversion,
        move_quality=move_quality,
        collapse=collapse,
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
    capture = capture_snapshots_uci(board, budgets, engine, multipv=multipv, limit_mode=limit_mode)
    return build_enriched_search_trace_record(
        fen,
        capture,
        engine,
        budgets=budgets,
        limit_mode=limit_mode,
        multipv=multipv,
        num_branches=num_branches,
    )


class FakeUciEngineForTests:
    """Test double for `SimpleEngine`: keyed responses `(budget, multipv)` or `(budget, multipv, epd)`."""

    def __init__(self, responses: dict[tuple[Any, ...], list[dict[str, Any]]]) -> None:
        self._responses = responses
        self.calls: list[tuple[Any, ...]] = []

    def analyse(self, board: chess.Board, limit: object, *, multipv: int) -> list[dict[str, Any]] | dict[str, Any]:
        depth = getattr(limit, "depth", None)
        nodes = getattr(limit, "nodes", None)
        budget = depth if depth is not None else (nodes if nodes is not None else 0)
        epd = board.epd()
        key3 = (budget, multipv, epd)
        key2 = (budget, multipv)
        self.calls.append(key3)
        if key3 in self._responses:
            return list(self._responses[key3])
        if key2 in self._responses:
            return list(self._responses[key2])
        raise KeyError(f"FakeUciEngineForTests: missing response for {key3!r} or {key2!r}")

    def quit(self) -> None:
        return None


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
