# Self-training Elo tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a run-oriented self-training pipeline that freezes immutable planner checkpoints, measures `relative_elo_vs_round0`, writes append-only Elo artifacts, redraws a persistent plot, and then start the first tracked training run.

**Architecture:** Keep `run_selftrain_loop()` as the low-level training primitive and add three thin layers around it: internal Elo primitives, durable Elo artifact storage/plotting, and a run-level orchestration module plus CLI. Every plotted point must come from a frozen round checkpoint evaluated against the run's immutable `round-0000` anchor, and the stored metric must stay explicitly labeled as internal relative Elo rather than absolute engine Elo.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x, `python-chess`, Matplotlib (Agg backend for file output), `pytest`

**Command Convention:** Every Python command in this plan must run inside the `chess` environment. Prefer `conda run -n chess ...` so the environment requirement stays explicit and reproducible.

---

### Task 1: Add internal Elo primitives and fixed opening-suite expansion

**Files:**
- Create: `src/neuralchessengine/eval/internal_elo.py`
- Test: `tests/unit/eval/test_internal_elo.py`

- [ ] **Step 1: Write the failing internal-Elo tests**

```python
import math

from neuralchessengine.eval.internal_elo import (
    DEFAULT_OPENING_MOVE_SEQUENCES,
    opening_fens_from_move_sequences,
    relative_elo_from_record,
)


def test_opening_fens_from_move_sequences_replays_legal_positions() -> None:
    fens = opening_fens_from_move_sequences(DEFAULT_OPENING_MOVE_SEQUENCES[:3])

    assert len(fens) == 3
    assert all(isinstance(fen, str) and " " in fen for fen in fens)
    assert fens[0] == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def test_relative_elo_from_record_smooths_extremes_and_round_zero_is_zero() -> None:
    assert relative_elo_from_record(wins=0, draws=0, losses=0) == 0.0

    perfect = relative_elo_from_record(wins=10, draws=0, losses=0)
    even = relative_elo_from_record(wins=5, draws=0, losses=5)
    collapsed = relative_elo_from_record(wins=0, draws=0, losses=10)

    assert math.isfinite(perfect)
    assert even == 0.0
    assert collapsed < 0.0 < perfect
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/eval/test_internal_elo.py -v`

Expected: FAIL because `neuralchessengine.eval.internal_elo` does not exist yet.

- [ ] **Step 3: Add the minimal Elo and opening-suite helpers**

```python
from __future__ import annotations

import math
from collections.abc import Sequence

import chess

DEFAULT_OPENING_MOVE_SEQUENCES: tuple[tuple[str, ...], ...] = (
    (),
    ("e2e4", "e7e5", "g1f3", "b8c6"),
    ("d2d4", "d7d5", "c2c4", "e7e6"),
    ("c2c4", "e7e5", "b1c3", "g8f6"),
    ("g1f3", "d7d5", "g2g3", "c7c6"),
)


def opening_fens_from_move_sequences(
    move_sequences: Sequence[Sequence[str]],
) -> tuple[str, ...]:
    fens: list[str] = []
    for sequence in move_sequences:
        board = chess.Board()
        for uci in sequence:
            move = chess.Move.from_uci(uci)
            if not board.is_legal(move):
                raise ValueError(f"illegal opening move {uci!r} for sequence {tuple(sequence)!r}")
            board.push(move)
        fens.append(board.fen())
    if not fens:
        raise ValueError("opening suite must contain at least one position")
    return tuple(fens)


def relative_elo_from_record(*, wins: int, draws: int, losses: int) -> float:
    games = wins + draws + losses
    if games == 0:
        return 0.0
    points = wins + 0.5 * draws
    score_hat = (points + 1.0) / (games + 2.0)
    return 400.0 * math.log10(score_hat / (1.0 - score_hat))
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `conda run -n chess python -m pytest tests/unit/eval/test_internal_elo.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/eval/internal_elo.py tests/unit/eval/test_internal_elo.py
git commit -m "feat(eval): add internal Elo primitives"
```

### Task 2: Add append-only Elo history and plot regeneration

**Files:**
- Create: `src/neuralchessengine/eval/elo_history.py`
- Test: `tests/unit/eval/test_elo_history.py`

- [ ] **Step 1: Write the failing history-and-plot tests**

```python
from pathlib import Path

from neuralchessengine.eval.elo_history import (
    MatchResultRecord,
    RatingPoint,
    append_match_records,
    append_rating_point,
    load_match_records,
    load_rating_points,
    write_elo_curve,
)


def test_append_match_records_preserves_existing_games(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "match_results.jsonl"
    append_match_records(
        jsonl_path,
        [
            MatchResultRecord(
                run_id="demo",
                round_index=1,
                opponent_kind="round0_anchor",
                candidate_checkpoint="planner-round-0001.pt",
                opponent_checkpoint="planner-round-0000.pt",
                start_fen="startpos",
                candidate_color="white",
                result="1-0",
                termination="checkmate",
                ply_count=17,
            )
        ],
    )
    append_match_records(
        jsonl_path,
        [
            MatchResultRecord(
                run_id="demo",
                round_index=1,
                opponent_kind="round0_anchor",
                candidate_checkpoint="planner-round-0001.pt",
                opponent_checkpoint="planner-round-0000.pt",
                start_fen="startpos",
                candidate_color="black",
                result="1/2-1/2",
                termination="stalemate",
                ply_count=42,
            )
        ],
    )

    records = load_match_records(jsonl_path)

    assert len(records) == 2
    assert {record.candidate_color for record in records} == {"white", "black"}


def test_append_rating_point_preserves_existing_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "ratings.csv"
    append_rating_point(
        csv_path,
        RatingPoint(
            run_id="demo",
            round_index=0,
            checkpoint_path="planner-round-0000.pt",
            anchor_checkpoint_path="planner-round-0000.pt",
            metric_name="relative_elo_vs_round0",
            relative_elo_vs_round0=0.0,
            wins=0,
            draws=0,
            losses=0,
            games=0,
            score=0.5,
            opening_suite_name="default",
            device="cpu",
            steps=2,
        ),
    )
    append_rating_point(
        csv_path,
        RatingPoint(
            run_id="demo",
            round_index=1,
            checkpoint_path="planner-round-0001.pt",
            anchor_checkpoint_path="planner-round-0000.pt",
            metric_name="relative_elo_vs_round0",
            relative_elo_vs_round0=32.0,
            wins=3,
            draws=1,
            losses=2,
            games=6,
            score=3.5 / 6.0,
            opening_suite_name="default",
            device="cpu",
            steps=2,
        ),
    )

    rows = load_rating_points(csv_path)

    assert [row.round_index for row in rows] == [0, 1]
    assert rows[-1].relative_elo_vs_round0 == 32.0


def test_write_elo_curve_creates_png_from_csv_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "ratings.csv"
    png_path = tmp_path / "elo_curve.png"
    append_rating_point(
        csv_path,
        RatingPoint("demo", 0, "planner-round-0000.pt", "planner-round-0000.pt", "relative_elo_vs_round0", 0.0, 0, 0, 0, 0, 0.5, "default", "cpu", 2),
    )
    append_rating_point(
        csv_path,
        RatingPoint("demo", 1, "planner-round-0001.pt", "planner-round-0000.pt", "relative_elo_vs_round0", 48.5, 4, 0, 2, 6, 4 / 6, "default", "cpu", 2),
    )

    write_elo_curve(csv_path, png_path)

    assert png_path.is_file()
    assert png_path.stat().st_size > 0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/eval/test_elo_history.py -v`

Expected: FAIL because `neuralchessengine.eval.elo_history` does not exist yet.

- [ ] **Step 3: Add the durable rating row and plotting helpers**

```python
from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile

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


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.tmp-", suffix=".tmp")
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, path)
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
        row = json.loads(line)
        records.append(MatchResultRecord(**row))
    return records


def append_rating_point(path: str | Path, point: RatingPoint) -> None:
    target = Path(path)
    rows = load_rating_points(target) if target.exists() else []
    rows.append(point)
    rows.sort(key=lambda item: item.round_index)
    from io import StringIO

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
    temp_output = output.with_suffix(output.suffix + ".tmp")
    fig.savefig(temp_output, dpi=200, bbox_inches="tight")
    os.replace(temp_output, output)
    plt.close(fig)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `conda run -n chess python -m pytest tests/unit/eval/test_elo_history.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/eval/elo_history.py tests/unit/eval/test_elo_history.py
git commit -m "feat(eval): add Elo history artifacts"
```

### Task 3: Add run-oriented self-training plus anchor evaluation orchestration

**Files:**
- Create: `src/neuralchessengine/training/selftrain_elo_run.py`
- Test: `tests/unit/training/test_selftrain_elo_run.py`

- [ ] **Step 1: Write the failing orchestration tests**

```python
from pathlib import Path

from neuralchessengine.config import ModelConfig
from neuralchessengine.training.selftrain_elo_run import SelfTrainEloRunConfig, run_selftrain_elo_run


def test_run_selftrain_elo_run_bootstraps_round_zero_and_appends_first_eval_point(tmp_path: Path) -> None:
    config = SelfTrainEloRunConfig(
        run_dir=tmp_path,
        rounds=1,
        eval_every=1,
        games=1,
        batch_size=1,
        max_train_plies=4,
        games_per_opening=1,
        max_eval_plies=4,
        device="cpu",
        steps=2,
    )

    summary = run_selftrain_elo_run(
        model_config=ModelConfig(d_model=64, num_heads=4, ffn_dim=128, num_layers=2, num_recurrent_steps=2, dropout=0.0),
        config=config,
    )

    assert (tmp_path / "planner-round-0000.pt").is_file()
    assert (tmp_path / "planner-round-0001.pt").is_file()
    assert (tmp_path / "elo" / "match_results.jsonl").is_file()
    assert (tmp_path / "elo" / "ratings.csv").is_file()
    assert (tmp_path / "elo" / "elo_curve.png").is_file()
    assert summary["last_round"] == 1


def test_run_selftrain_elo_run_resumes_and_appends_new_rating_point(tmp_path: Path) -> None:
    config = SelfTrainEloRunConfig(
        run_dir=tmp_path,
        rounds=1,
        eval_every=1,
        games=1,
        batch_size=1,
        max_train_plies=4,
        games_per_opening=1,
        max_eval_plies=4,
        device="cpu",
        steps=2,
    )
    model_config = ModelConfig(d_model=64, num_heads=4, ffn_dim=128, num_layers=2, num_recurrent_steps=2, dropout=0.0)

    run_selftrain_elo_run(model_config=model_config, config=config)
    summary = run_selftrain_elo_run(model_config=model_config, config=config, resume=True)

    assert summary["last_round"] == 2
    assert summary["total_rating_points"] == 3  # round 0 + round 1 + round 2
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/training/test_selftrain_elo_run.py -v`

Expected: FAIL because `neuralchessengine.training.selftrain_elo_run` does not exist yet.

- [ ] **Step 3: Add the orchestration module around the current self-train loop**

```python
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from neuralchessengine.config import ModelConfig
from neuralchessengine.eval.elo_history import RatingPoint, append_rating_point, write_elo_curve
from neuralchessengine.eval.internal_elo import DEFAULT_OPENING_MOVE_SEQUENCES, opening_fens_from_move_sequences, relative_elo_from_record
from neuralchessengine.pretrain.checkpoint import save_representation_pretrainer_checkpoint, warm_start_recurrent_planner_from_pretrainer
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.runtime.planner_checkpoint import save_recurrent_planner_checkpoint
from neuralchessengine.selfplay import SelfPlayConfig, play_selfplay_game
from neuralchessengine.selfplay.watch import load_model_match_selectors
from neuralchessengine.training.selftrain_loop import SelfTrainLoopConfig, run_selftrain_loop


@dataclass(frozen=True)
class SelfTrainEloRunConfig:
    run_dir: str | Path
    rounds: int
    eval_every: int = 1
    games: int = 1
    batch_size: int = 1
    max_train_plies: int = 8
    games_per_opening: int = 1
    max_eval_plies: int = 64
    device: str = "cpu"
    steps: int = 2
    opening_move_sequences: tuple[tuple[str, ...], ...] = DEFAULT_OPENING_MOVE_SEQUENCES


def _run_paths(run_dir: Path) -> dict[str, Path]:
    elo_dir = run_dir / "elo"
    return {
        "pretrainer_latest": run_dir / "pretrainer-latest.pt",
        "planner_latest": run_dir / "planner-latest.pt",
        "training_rounds": run_dir / "training-rounds.jsonl",
        "match_results": elo_dir / "match_results.jsonl",
        "ratings_csv": elo_dir / "ratings.csv",
        "elo_curve": elo_dir / "elo_curve.png",
    }


def _bootstrap_round_zero(model_config: ModelConfig, config: SelfTrainEloRunConfig, paths: dict[str, Path]) -> None:
    pretrainer = RepresentationPretrainer(model_config)
    save_representation_pretrainer_checkpoint(pretrainer, paths["pretrainer_latest"], model_config=model_config)
    planner = warm_start_recurrent_planner_from_pretrainer(pretrainer, model_config=model_config)
    save_recurrent_planner_checkpoint(planner, paths["planner_latest"], model_config=model_config)
    shutil.copy2(paths["planner_latest"], Path(config.run_dir) / "planner-round-0000.pt")
    append_rating_point(
        paths["ratings_csv"],
        RatingPoint("default", 0, "planner-round-0000.pt", "planner-round-0000.pt", "relative_elo_vs_round0", 0.0, 0, 0, 0, 0, 0.5, "default", config.device, config.steps),
    )
    write_elo_curve(paths["ratings_csv"], paths["elo_curve"])
```

```python
def _evaluate_against_round_zero(
    *,
    round_index: int,
    candidate_checkpoint: Path,
    anchor_checkpoint: Path,
    config: SelfTrainEloRunConfig,
) -> tuple[int, int, int, list[MatchResultRecord]]:
    wins = draws = losses = 0
    match_records: list[MatchResultRecord] = []
    opening_fens = opening_fens_from_move_sequences(config.opening_move_sequences)
    for opening_fen in opening_fens:
        white, black = load_model_match_selectors(
            white_checkpoint=candidate_checkpoint,
            black_checkpoint=anchor_checkpoint,
            device=config.device,
            white_max_recurrent_steps=config.steps,
            black_max_recurrent_steps=config.steps,
        )
        outcome = play_selfplay_game(white, black, config=SelfPlayConfig(start_fen=opening_fen, max_plies=config.max_eval_plies))
        if outcome.result == "1-0":
            wins += 1
        elif outcome.result == "1/2-1/2":
            draws += 1
        elif outcome.result == "0-1":
            losses += 1
        match_records.append(
            MatchResultRecord(
                run_id="demo",
                round_index=round_index,
                opponent_kind="round0_anchor",
                candidate_checkpoint=str(candidate_checkpoint),
                opponent_checkpoint=str(anchor_checkpoint),
                start_fen=opening_fen,
                candidate_color="white",
                result=outcome.result,
                termination=outcome.termination,
                ply_count=outcome.ply_count,
            )
        )

        white, black = load_model_match_selectors(
            white_checkpoint=anchor_checkpoint,
            black_checkpoint=candidate_checkpoint,
            device=config.device,
            white_max_recurrent_steps=config.steps,
            black_max_recurrent_steps=config.steps,
        )
        outcome = play_selfplay_game(white, black, config=SelfPlayConfig(start_fen=opening_fen, max_plies=config.max_eval_plies))
        if outcome.result == "0-1":
            wins += 1
        elif outcome.result == "1/2-1/2":
            draws += 1
        elif outcome.result == "1-0":
            losses += 1
        match_records.append(
            MatchResultRecord(
                run_id="demo",
                round_index=round_index,
                opponent_kind="round0_anchor",
                candidate_checkpoint=str(candidate_checkpoint),
                opponent_checkpoint=str(anchor_checkpoint),
                start_fen=opening_fen,
                candidate_color="black",
                result=outcome.result,
                termination=outcome.termination,
                ply_count=outcome.ply_count,
            )
        )
    return wins, draws, losses, match_records
```

```python
def run_selftrain_elo_run(*, model_config: ModelConfig, config: SelfTrainEloRunConfig, resume: bool = False) -> dict[str, int]:
    run_dir = Path(config.run_dir)
    paths = _run_paths(run_dir)
    if not resume:
        _bootstrap_round_zero(model_config, config, paths)

    total_rounds = 0
    while total_rounds < config.rounds:
        records = run_selftrain_loop(
            model_config=model_config,
            loop_config=SelfTrainLoopConfig(
                rounds=config.eval_every,
                new_games_per_round=config.games,
                batch_size=config.batch_size,
                max_plies=config.max_train_plies,
                selector_mode="planner",
            ),
            pretrainer_checkpoint_path=paths["pretrainer_latest"],
            planner_checkpoint_path=paths["planner_latest"],
            round_metrics_path=paths["training_rounds"],
            device=config.device,
            resume=True,
        )
        total_rounds = records[-1]["round_index"]
        frozen_checkpoint = run_dir / f"planner-round-{total_rounds:04d}.pt"
        shutil.copy2(paths["planner_latest"], frozen_checkpoint)
        wins, draws, losses, match_records = _evaluate_against_round_zero(
            round_index=total_rounds,
            candidate_checkpoint=frozen_checkpoint,
            anchor_checkpoint=run_dir / "planner-round-0000.pt",
            config=config,
        )
        append_match_records(paths["match_results"], match_records)
        append_rating_point(
            paths["ratings_csv"],
            RatingPoint(
                run_id=run_dir.name,
                round_index=total_rounds,
                checkpoint_path=str(frozen_checkpoint),
                anchor_checkpoint_path=str(run_dir / "planner-round-0000.pt"),
                metric_name="relative_elo_vs_round0",
                relative_elo_vs_round0=relative_elo_from_record(wins=wins, draws=draws, losses=losses),
                wins=wins,
                draws=draws,
                losses=losses,
                games=wins + draws + losses,
                score=(wins + 0.5 * draws) / max(1, wins + draws + losses),
                opening_suite_name="default",
                device=config.device,
                steps=config.steps,
            ),
        )
        write_elo_curve(paths["ratings_csv"], paths["elo_curve"])
        if total_rounds >= config.rounds:
            break
    return {"last_round": total_rounds, "total_rating_points": len(load_rating_points(paths["ratings_csv"]))}
```

- [ ] **Step 4: Run the orchestration tests to verify they pass**

Run: `conda run -n chess python -m pytest tests/unit/training/test_selftrain_elo_run.py -v`

Expected: PASS after tightening any resume/bootstrap or round-freezing edge cases exposed by the tests.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/training/selftrain_elo_run.py tests/unit/training/test_selftrain_elo_run.py
git commit -m "feat(training): add self-train Elo run orchestration"
```

### Task 4: Add the experiment CLI and subprocess integration coverage

**Files:**
- Create: `scripts/run_selftrain_elo_experiment.py`
- Test: `tests/integration/test_run_selftrain_elo_experiment_script.py`

- [ ] **Step 1: Write the failing CLI integration test**

```python
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_run_selftrain_elo_experiment_script_creates_rating_artifacts(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_selftrain_elo_experiment.py"),
            "--run-dir",
            str(run_dir),
            "--rounds",
            "1",
            "--eval-every",
            "1",
            "--games",
            "1",
            "--batch-size",
            "1",
            "--max-plies",
            "2",
            "--max-eval-plies",
            "4",
            "--games-per-opening",
            "1",
            "--steps",
            "2",
            "--device",
            "cpu",
            "--d-model",
            "64",
            "--num-heads",
            "4",
            "--ffn-dim",
            "128",
            "--num-layers",
            "2",
            "--num-recurrent-steps",
            "2",
            "--dropout",
            "0.0",
        ],
        text=True,
        capture_output=True,
        cwd=str(ROOT),
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["total_rounds_completed"] == 1
    assert (run_dir / "planner-round-0000.pt").is_file()
    assert (run_dir / "planner-round-0001.pt").is_file()
    assert (run_dir / "elo" / "match_results.jsonl").is_file()
    assert (run_dir / "elo" / "ratings.csv").is_file()
    assert (run_dir / "elo" / "elo_curve.png").is_file()
```

- [ ] **Step 2: Run the integration test to verify it fails**

Run: `conda run -n chess python -m pytest tests/integration/test_run_selftrain_elo_experiment_script.py -v`

Expected: FAIL because `scripts/run_selftrain_elo_experiment.py` does not exist yet.

- [ ] **Step 3: Add the thin CLI wrapper**

```python
"""Run a self-training experiment with internal Elo tracking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.config import ModelConfig
from neuralchessengine.training.selftrain_elo_run import SelfTrainEloRunConfig, run_selftrain_elo_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-plies", type=int, default=8)
    parser.add_argument("--max-eval-plies", type=int, default=64)
    parser.add_argument("--games-per-opening", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-recurrent-steps", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    args = parser.parse_args()

    model_config = ModelConfig(
        d_model=args.d_model,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        num_layers=args.num_layers,
        num_recurrent_steps=args.num_recurrent_steps,
        dropout=args.dropout,
    )
    config = SelfTrainEloRunConfig(
        run_dir=args.run_dir,
        rounds=args.rounds,
        eval_every=args.eval_every,
        games=args.games,
        batch_size=args.batch_size,
        max_train_plies=args.max_plies,
        games_per_opening=args.games_per_opening,
        max_eval_plies=args.max_eval_plies,
        device=args.device,
        steps=args.steps,
    )
    run_summary = run_selftrain_elo_run(model_config=model_config, config=config, resume=args.resume)
    summary = {
        "run_dir": str(args.run_dir),
        "total_rounds_completed": run_summary["last_round"],
        "total_rating_points": run_summary["total_rating_points"],
        "ratings_csv": str(args.run_dir / "elo" / "ratings.csv"),
        "elo_curve": str(args.run_dir / "elo" / "elo_curve.png"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the integration test to verify it passes**

Run: `conda run -n chess python -m pytest tests/integration/test_run_selftrain_elo_experiment_script.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add scripts/run_selftrain_elo_experiment.py tests/integration/test_run_selftrain_elo_experiment_script.py
git commit -m "feat(scripts): add self-train Elo experiment CLI"
```

### Task 5: Run the first tracked training job and verify the initial curve

**Files:**
- Output only: `artifacts/selftrain/<run_id>/...`

- [ ] **Step 1: Check whether CUDA is available for the run**

Run: `conda run -n chess python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"`

Expected: Prints `cuda` when a GPU is available, otherwise `cpu`.

- [ ] **Step 2: Start the first tracked run with a conservative configuration**

Run:

```bash
conda run -n chess python scripts/run_selftrain_elo_experiment.py \
  --run-dir artifacts/selftrain/initial-elo \
  --rounds 3 \
  --eval-every 1 \
  --games 1 \
  --batch-size 1 \
  --max-plies 4 \
  --max-eval-plies 8 \
  --games-per-opening 1 \
  --steps 2 \
  --device cpu \
  --d-model 64 \
  --num-heads 4 \
  --ffn-dim 128 \
  --num-layers 2 \
  --num-recurrent-steps 2 \
  --dropout 0.0
```

Expected: JSON summary showing at least `total_rounds_completed`, plus on-disk artifacts under `artifacts/selftrain/initial-elo/`.

- [ ] **Step 3: Verify the first tracked artifacts exist**

Run:

```bash
conda run -n chess python -m pytest tests/unit/eval/test_internal_elo.py tests/unit/eval/test_elo_history.py tests/unit/training/test_selftrain_elo_run.py tests/integration/test_run_selftrain_elo_experiment_script.py -v
```

Expected: PASS.

Then manually verify these files exist:

- `artifacts/selftrain/initial-elo/planner-round-0000.pt`
- `artifacts/selftrain/initial-elo/planner-round-0001.pt`
- `artifacts/selftrain/initial-elo/elo/ratings.csv`
- `artifacts/selftrain/initial-elo/elo/elo_curve.png`

- [ ] **Step 4: Verify the watched-play path still accepts the latest planner**

Run:

```bash
conda run -n chess python scripts/play_model_match.py \
  --checkpoint artifacts/selftrain/initial-elo/planner-latest.pt \
  --device cpu \
  --steps 2 \
  --max-plies 4
```

Expected: Human-readable move log, result, termination, and PGN printed without traceback.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/eval/internal_elo.py src/neuralchessengine/eval/elo_history.py src/neuralchessengine/training/selftrain_elo_run.py scripts/run_selftrain_elo_experiment.py tests/unit/eval/test_internal_elo.py tests/unit/eval/test_elo_history.py tests/unit/training/test_selftrain_elo_run.py tests/integration/test_run_selftrain_elo_experiment_script.py
git commit -m "feat(training): track internal Elo across self-train runs"
```
