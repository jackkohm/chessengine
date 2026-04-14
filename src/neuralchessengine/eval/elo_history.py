"""Append-only match/rating history and Elo curve plotting."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class MatchResultRecord:
    run_id: str
    round_index: int
    opponent_kind: str
    candidate_checkpoint: str
    opponent_checkpoint: str
    start_fen: str
    candidate_color: str
    result: str
    termination: str
    ply_count: int


@dataclass(frozen=True)
class RatingPoint:
    run_id: str
    round_index: int
    checkpoint_path: str
    anchor_checkpoint_path: str
    metric_name: str
    relative_elo_vs_round0: float
    wins: int
    draws: int
    losses: int
    games: int
    score: float
    opening_suite_name: str
    device: str
    steps: int


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    try:
        directory_fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.tmp-", suffix=".tmp")
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        temp_path.write_text(text, encoding="utf-8")
        _fsync_file(temp_path)
        os.replace(temp_path, path)
        _fsync_directory(path.parent)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def append_match_records(path: str | Path, records: list[MatchResultRecord]) -> None:
    target = Path(path)
    existing = load_match_records(target) if target.exists() else []
    payload = "\n".join(json.dumps(asdict(record), sort_keys=True) for record in [*existing, *records]) + "\n"
    _atomic_write_text(target, payload)


def load_match_records(path: str | Path) -> list[MatchResultRecord]:
    target = Path(path)
    if not target.exists():
        return []
    records: list[MatchResultRecord] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        records.append(MatchResultRecord(**row))
    return records


def append_rating_point(path: str | Path, point: RatingPoint) -> None:
    target = Path(path)
    rows = load_rating_points(target) if target.exists() else []
    rows.append(point)
    rows.sort(key=lambda item: item.round_index)
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(asdict(point).keys()))
    writer.writeheader()
    for row in rows:
        writer.writerow(asdict(row))
    _atomic_write_text(target, buffer.getvalue())


def load_rating_points(path: str | Path) -> list[RatingPoint]:
    target = Path(path)
    if not target.exists():
        return []
    with target.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [
            RatingPoint(
                run_id=row["run_id"],
                round_index=int(row["round_index"]),
                checkpoint_path=row["checkpoint_path"],
                anchor_checkpoint_path=row["anchor_checkpoint_path"],
                metric_name=row["metric_name"],
                relative_elo_vs_round0=float(row["relative_elo_vs_round0"]),
                wins=int(row["wins"]),
                draws=int(row["draws"]),
                losses=int(row["losses"]),
                games=int(row["games"]),
                score=float(row["score"]),
                opening_suite_name=row["opening_suite_name"],
                device=row["device"],
                steps=int(row["steps"]),
            )
            for row in reader
        ]


def write_elo_curve(csv_path: str | Path, png_path: str | Path) -> None:
    points = load_rating_points(csv_path)
    if not points:
        raise ValueError("cannot plot Elo curve without rating points")
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    xs = [point.round_index for point in points]
    ys = [point.relative_elo_vs_round0 for point in points]
    ax.plot(xs, ys, marker="o", linewidth=2)
    ax.set_xlabel("Training round")
    ax.set_ylabel("Relative Elo vs round 0")
    ax.set_title("Self-training Elo curve")
    ax.grid(True, alpha=0.3)
    output = Path(png_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep a real image extension so Matplotlib and viewers infer PNG; ".png.tmp" breaks format detection.
    temp_output = output.parent / f"{output.stem}.tmp{output.suffix}"
    try:
        fig.savefig(temp_output, format="png", dpi=200, bbox_inches="tight")
        _fsync_file(temp_output)
        os.replace(temp_output, output)
        _fsync_directory(output.parent)
    except Exception:
        temp_output.unlink(missing_ok=True)
        raise
    finally:
        plt.close(fig)
