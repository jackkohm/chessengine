import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from neuralchessengine.data.endgame_corpus import (
    EndgameCorpusRecord,
    build_endgame_tablebase_join_index,
    tablebase_join_key,
)

TablebaseWdlLabel = Literal["win", "draw", "loss"]


@dataclass(frozen=True)
class SearchSnapshot:
    budget: int
    ranked_moves: tuple[str, ...]
    # Full PV lines (multi-PV order). Empty when absent in JSON or not generated.
    principal_variations: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class SearchBranch:
    move: str
    reply_move: str
    wdl: tuple[float, float, float]
    hazard: float


@dataclass(frozen=True)
class SearchTraceRecord:
    fen: str
    snapshots: tuple[SearchSnapshot, ...]
    branches: tuple[SearchBranch, ...]
    wdl: tuple[float, float, float]
    mate_distance: tuple[float, ...]
    conversion: tuple[float, ...]
    move_quality: tuple[float, ...]
    collapse: tuple[float, ...]
    # Optional ground truth from a precomputed endgame corpus (joined on `tablebase_join_key(fen)`).
    tb_wdl: TablebaseWdlLabel | None = None
    tb_dtm: int | None = None
    tb_dtz: int | None = None


def _principal_variations_from_payload(snapshot: dict) -> tuple[tuple[str, ...], ...]:
    raw = snapshot.get("principal_variations") or []
    return tuple(tuple(line) for line in raw)


def search_trace_record_to_dict(record: SearchTraceRecord) -> dict:
    """Serialize a record to a JSON-compatible dict (optional fields omitted when empty)."""
    snapshots_out: list[dict] = []
    for snapshot in record.snapshots:
        snap: dict = {
            "budget": snapshot.budget,
            "ranked_moves": list(snapshot.ranked_moves),
        }
        if snapshot.principal_variations:
            snap["principal_variations"] = [list(line) for line in snapshot.principal_variations]
        snapshots_out.append(snap)
    out: dict = {
        "fen": record.fen,
        "snapshots": snapshots_out,
        "branches": [
            {
                "move": branch.move,
                "reply_move": branch.reply_move,
                "wdl": list(branch.wdl),
                "hazard": branch.hazard,
            }
            for branch in record.branches
        ],
        "wdl": list(record.wdl),
        "mate_distance": list(record.mate_distance),
        "conversion": list(record.conversion),
        "move_quality": list(record.move_quality),
        "collapse": list(record.collapse),
    }
    if record.tb_wdl is not None:
        out["tb_wdl"] = record.tb_wdl
    if record.tb_dtm is not None:
        out["tb_dtm"] = record.tb_dtm
    if record.tb_dtz is not None:
        out["tb_dtz"] = record.tb_dtz
    return out


def dumps_search_trace_line(record: SearchTraceRecord) -> str:
    return json.dumps(search_trace_record_to_dict(record), ensure_ascii=False)


def normalize_fen_for_tablebase_join(fen: str) -> str:
    """Alias for `tablebase_join_key` (explicit join path for search traces)."""
    return tablebase_join_key(fen)


def _optional_tb_int(payload: dict, key: str) -> int | None:
    if key not in payload:
        return None
    raw = payload[key]
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{key} must be an integer or null, got {type(raw).__name__}")
    return int(raw)


def _optional_tb_wdl(payload: dict) -> TablebaseWdlLabel | None:
    if "tb_wdl" not in payload:
        return None
    raw = payload["tb_wdl"]
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"tb_wdl must be a string or null, got {type(raw).__name__}")
    lowered = raw.lower()
    if lowered in ("win", "draw", "loss"):
        return lowered  # type: ignore[return-value]
    raise ValueError(f"tb_wdl must be one of win, draw, loss; got {raw!r}")


def enrich_search_trace_records_with_tablebase_labels(
    records: Sequence[SearchTraceRecord],
    *,
    corpus_path: Path | None = None,
    join_index: dict[str, EndgameCorpusRecord] | None = None,
) -> list[SearchTraceRecord]:
    """Attach optional `tb_*` fields where `tablebase_join_key(record.fen)` matches an endgame CSV row."""
    if join_index is None:
        if corpus_path is None:
            raise ValueError("corpus_path is required when join_index is omitted")
        join_index = build_endgame_tablebase_join_index(corpus_path)
    index = join_index
    out: list[SearchTraceRecord] = []
    for rec in records:
        key = tablebase_join_key(rec.fen)
        match = index.get(key)
        if match is None:
            out.append(rec)
            continue
        out.append(
            replace(
                rec,
                tb_wdl=match.wdl.value,
                tb_dtm=match.dtm,
                tb_dtz=match.dtz,
            )
        )
    return out


def _tuple_floats(payload: dict, key: str, length: int, default: tuple[float, ...]) -> tuple[float, ...]:
    raw = payload.get(key)
    if raw is None:
        return default
    out = tuple(float(x) for x in raw)
    if len(out) != length:
        raise ValueError(f"{key} must have length {length}, got {len(out)}")
    return out


def load_search_trace_records(path: Path) -> list[SearchTraceRecord]:
    """Load JSONL records; missing optional label keys default to zero vectors (legacy traces)."""
    records: list[SearchTraceRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            records.append(
                SearchTraceRecord(
                    fen=payload["fen"],
                    snapshots=tuple(
                        SearchSnapshot(
                            budget=int(snapshot["budget"]),
                            ranked_moves=tuple(snapshot["ranked_moves"]),
                            principal_variations=_principal_variations_from_payload(snapshot),
                        )
                        for snapshot in payload["snapshots"]
                    ),
                    branches=tuple(
                        SearchBranch(
                            move=branch["move"],
                            reply_move=branch["reply_move"],
                            wdl=_tuple_floats(branch, "wdl", 3, (0.0, 0.0, 0.0)),
                            hazard=float(branch["hazard"]) if "hazard" in branch else 0.0,
                        )
                        for branch in payload["branches"]
                    ),
                    wdl=_tuple_floats(payload, "wdl", 3, (0.0, 0.0, 0.0)),
                    mate_distance=_tuple_floats(payload, "mate_distance", 6, (0.0,) * 6),
                    conversion=_tuple_floats(payload, "conversion", 4, (0.0,) * 4),
                    move_quality=_tuple_floats(payload, "move_quality", 8, (0.0,) * 8),
                    collapse=_tuple_floats(payload, "collapse", 4, (0.0,) * 4),
                    tb_wdl=_optional_tb_wdl(payload),
                    tb_dtm=_optional_tb_int(payload, "tb_dtm"),
                    tb_dtz=_optional_tb_int(payload, "tb_dtz"),
                )
            )
    return records
