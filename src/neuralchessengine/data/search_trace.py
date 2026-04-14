import json
from dataclasses import dataclass
from pathlib import Path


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
    return {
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


def dumps_search_trace_line(record: SearchTraceRecord) -> str:
    return json.dumps(search_trace_record_to_dict(record), ensure_ascii=False)


def load_search_trace_records(path: Path) -> list[SearchTraceRecord]:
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
                            wdl=tuple(branch["wdl"]),
                            hazard=float(branch["hazard"]),
                        )
                        for branch in payload["branches"]
                    ),
                    wdl=tuple(payload["wdl"]),
                    mate_distance=tuple(payload["mate_distance"]),
                    conversion=tuple(payload["conversion"]),
                    move_quality=tuple(payload["move_quality"]),
                    collapse=tuple(payload["collapse"]),
                )
            )
    return records
