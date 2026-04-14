import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SearchSnapshot:
    budget: int
    ranked_moves: tuple[str, ...]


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
