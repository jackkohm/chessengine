"""Run-oriented self-training with frozen planner rounds and anchor-relative Elo tracking."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Literal

import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.eval.elo_history import (
    MatchResultRecord,
    RatingPoint,
    append_match_records,
    append_rating_point,
    load_match_records,
    load_rating_points,
    write_elo_curve,
)
from neuralchessengine.eval.internal_elo import (
    DEFAULT_OPENING_MOVE_SEQUENCES,
    opening_fens_from_move_sequences,
    relative_elo_from_record,
)
from neuralchessengine.pretrain.checkpoint import (
    load_representation_pretrainer_checkpoint,
    save_representation_pretrainer_checkpoint,
    warm_start_recurrent_planner_from_pretrainer,
)
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.runtime.planner_checkpoint import (
    load_recurrent_planner_checkpoint,
    save_recurrent_planner_checkpoint,
)
from neuralchessengine.selfplay import RecentGamesBuffer, SelfPlayConfig, play_selfplay_game
from neuralchessengine.selfplay.watch import load_model_match_selectors
from neuralchessengine.training.selftrain_loop import (
    DEFAULT_LEARNING_RATE,
    SelfTrainLoopConfig,
    _serialize_training_state,
    run_selftrain_loop,
)
from neuralchessengine.training.train_step import build_optimizer

SelectorMode = Literal["first-legal", "planner"]
RUN_STATE_FORMAT_VERSION = 1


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
    run_id: str | None = None
    selector_mode: SelectorMode = "planner"

    def __post_init__(self) -> None:
        if self.rounds < 1:
            raise ValueError("rounds must be at least 1")
        if self.eval_every < 1:
            raise ValueError("eval_every must be at least 1")
        if self.games_per_opening < 1:
            raise ValueError("games_per_opening must be at least 1")
        if self.max_eval_plies < 1:
            raise ValueError("max_eval_plies must be at least 1")
        if self.steps < 1:
            raise ValueError("steps must be at least 1")


@dataclass(frozen=True)
class EloRunState:
    last_rated_round: int
    pending_eval_round: int | None = None


def _run_id(config: SelfTrainEloRunConfig) -> str:
    if config.run_id is not None:
        return config.run_id
    return Path(config.run_dir).name


def run_paths(run_dir: str | Path) -> dict[str, Path]:
    """Stable layout for checkpoints, metrics, and Elo artifacts under ``run_dir``."""
    root = Path(run_dir)
    elo_dir = root / "elo"
    return {
        "run_dir": root,
        "elo_dir": elo_dir,
        "pretrainer_latest": root / "pretrainer-latest.pt",
        "planner_latest": root / "planner-latest.pt",
        "training_rounds": root / "training-rounds.jsonl",
        "anchor_planner": root / "planner-round-0000.pt",
        "run_state": root / "run-state.json",
        "match_results": elo_dir / "match_results.jsonl",
        "ratings_csv": elo_dir / "ratings.csv",
        "elo_curve": elo_dir / "elo_curve.png",
    }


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
    fd, temp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.tmp-",
        suffix=".json",
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        _fsync_directory(path.parent)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _write_run_state(path: Path, *, last_rated_round: int, pending_eval_round: int | None) -> None:
    payload = {
        "format_version": RUN_STATE_FORMAT_VERSION,
        "last_rated_round": last_rated_round,
        "pending_eval_round": pending_eval_round,
    }
    _atomic_write_text(path, json.dumps(payload, sort_keys=True))


def _load_run_state(path: Path) -> EloRunState:
    if not path.exists():
        return EloRunState(last_rated_round=0, pending_eval_round=None)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format_version") != RUN_STATE_FORMAT_VERSION:
        raise ValueError("unsupported run-state format_version")
    last_rated_round = payload.get("last_rated_round")
    pending_eval_round = payload.get("pending_eval_round")
    if not isinstance(last_rated_round, int) or last_rated_round < 0:
        raise ValueError("run-state last_rated_round must be a non-negative integer")
    if pending_eval_round is not None and (
        not isinstance(pending_eval_round, int) or pending_eval_round < 0
    ):
        raise ValueError("run-state pending_eval_round must be null or a non-negative integer")
    return EloRunState(last_rated_round=last_rated_round, pending_eval_round=pending_eval_round)


def _latest_rated_round(ratings_csv: Path) -> int:
    points = load_rating_points(ratings_csv)
    return points[-1].round_index if points else 0


def _ensure_fresh_run_dir_is_empty(paths: dict[str, Path]) -> None:
    artifact_paths = (
        paths["pretrainer_latest"],
        paths["planner_latest"],
        paths["training_rounds"],
        paths["anchor_planner"],
        paths["run_state"],
        paths["match_results"],
        paths["ratings_csv"],
        paths["elo_curve"],
    )
    if any(path.exists() for path in artifact_paths):
        raise ValueError(
            "run_dir already contains Elo training artifacts; use resume=True or choose a new run_dir"
        )


def _opening_suite_name(config: SelfTrainEloRunConfig) -> str:
    return "default" if config.opening_move_sequences == DEFAULT_OPENING_MOVE_SEQUENCES else "custom"


def _expected_match_record_count(config: SelfTrainEloRunConfig) -> int:
    return len(opening_fens_from_move_sequences(config.opening_move_sequences)) * config.games_per_opening * 2


def _counts_from_match_records(records: list[MatchResultRecord]) -> tuple[int, int, int]:
    wins = draws = losses = 0
    for record in records:
        if record.result in {"1/2-1/2", "*"}:
            draws += 1
        elif record.result == "1-0":
            if record.candidate_color == "white":
                wins += 1
            else:
                losses += 1
        elif record.result == "0-1":
            if record.candidate_color == "black":
                wins += 1
            else:
                losses += 1
        else:
            raise ValueError(f"unexpected match result {record.result!r} in stored match records")
    return wins, draws, losses


def _loop_config_template(config: SelfTrainEloRunConfig) -> SelfTrainLoopConfig:
    return SelfTrainLoopConfig(
        rounds=1,
        new_games_per_round=config.games,
        batch_size=config.batch_size,
        max_plies=config.max_train_plies,
        selector_mode=config.selector_mode,
    )


def _bootstrap_round_zero(
    *,
    model_config: ModelConfig,
    config: SelfTrainEloRunConfig,
    paths: dict[str, Path],
    run_id: str,
) -> None:
    """Initialize anchor checkpoint, latest checkpoints with round-0 training state, and first rating row."""
    dev = torch.device(config.device)
    run_dir = paths["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    paths["elo_dir"].mkdir(parents=True, exist_ok=True)

    pretrainer = RepresentationPretrainer(model_config).to(dev)
    setattr(pretrainer, "_checkpoint_model_config", model_config)

    template = _loop_config_template(config)
    buffer_capacity = template.effective_buffer_capacity()
    buffer = RecentGamesBuffer(buffer_capacity)
    optimizer = build_optimizer(pretrainer, learning_rate=DEFAULT_LEARNING_RATE)
    training_state = _serialize_training_state(
        completed_rounds=0,
        buffer=buffer,
        buffer_capacity=buffer_capacity,
        optimizer=optimizer,
    )
    save_representation_pretrainer_checkpoint(
        pretrainer,
        paths["pretrainer_latest"],
        model_config=model_config,
        training_state=training_state,
    )

    planner = warm_start_recurrent_planner_from_pretrainer(pretrainer, model_config=model_config)
    save_recurrent_planner_checkpoint(planner, paths["planner_latest"], model_config=model_config)
    save_recurrent_planner_checkpoint(planner, paths["anchor_planner"], model_config=model_config)

    append_rating_point(
        paths["ratings_csv"],
        RatingPoint(
            run_id=run_id,
            round_index=0,
            checkpoint_path=str(paths["anchor_planner"]),
            anchor_checkpoint_path=str(paths["anchor_planner"]),
            metric_name="relative_elo_vs_round0",
            relative_elo_vs_round0=0.0,
            wins=0,
            draws=0,
            losses=0,
            games=0,
            score=0.5,
            opening_suite_name=_opening_suite_name(config),
            device=config.device,
            steps=config.steps,
        ),
    )
    write_elo_curve(paths["ratings_csv"], paths["elo_curve"])
    _write_run_state(paths["run_state"], last_rated_round=0, pending_eval_round=None)


def _freeze_planner_round(
    *,
    planner_latest: Path,
    frozen_path: Path,
    model_config: ModelConfig,
    device: torch.device,
) -> None:
    planner = load_recurrent_planner_checkpoint(planner_latest, device=device)
    save_recurrent_planner_checkpoint(planner, frozen_path, model_config=model_config)


def _ensure_frozen_checkpoint(
    *,
    paths: dict[str, Path],
    round_index: int,
    model_config: ModelConfig,
    device: torch.device,
) -> Path:
    frozen_path = paths["run_dir"] / f"planner-round-{round_index:04d}.pt"
    if not frozen_path.exists():
        _freeze_planner_round(
            planner_latest=paths["planner_latest"],
            frozen_path=frozen_path,
            model_config=model_config,
            device=device,
        )
    return frozen_path


def _evaluate_against_round_zero(
    *,
    run_id: str,
    round_index: int,
    candidate_checkpoint: Path,
    anchor_checkpoint: Path,
    config: SelfTrainEloRunConfig,
) -> tuple[int, int, int, list[MatchResultRecord]]:
    wins = draws = losses = 0
    match_records: list[MatchResultRecord] = []
    opening_fens = opening_fens_from_move_sequences(config.opening_move_sequences)

    for opening_fen in opening_fens:
        for _ in range(config.games_per_opening):
            white, black = load_model_match_selectors(
                white_checkpoint=candidate_checkpoint,
                black_checkpoint=anchor_checkpoint,
                device=config.device,
                white_max_recurrent_steps=config.steps,
                black_max_recurrent_steps=config.steps,
            )
            outcome = play_selfplay_game(
                white,
                black,
                config=SelfPlayConfig(start_fen=opening_fen, max_plies=config.max_eval_plies),
            )
            if outcome.result == "1-0":
                wins += 1
            elif outcome.result in {"1/2-1/2", "*"}:
                draws += 1
            elif outcome.result == "0-1":
                losses += 1
            match_records.append(
                MatchResultRecord(
                    run_id=run_id,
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
            outcome = play_selfplay_game(
                white,
                black,
                config=SelfPlayConfig(start_fen=opening_fen, max_plies=config.max_eval_plies),
            )
            if outcome.result == "0-1":
                wins += 1
            elif outcome.result in {"1/2-1/2", "*"}:
                draws += 1
            elif outcome.result == "1-0":
                losses += 1
            match_records.append(
                MatchResultRecord(
                    run_id=run_id,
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


def _finalize_round_evaluation(
    *,
    run_id: str,
    round_index: int,
    model_config: ModelConfig,
    config: SelfTrainEloRunConfig,
    paths: dict[str, Path],
    device: torch.device,
    last_rated_round: int,
) -> int:
    frozen_checkpoint = _ensure_frozen_checkpoint(
        paths=paths,
        round_index=round_index,
        model_config=model_config,
        device=device,
    )
    existing_round_records = [
        record
        for record in load_match_records(paths["match_results"])
        if record.round_index == round_index and record.candidate_checkpoint == str(frozen_checkpoint)
    ]
    expected_records = _expected_match_record_count(config)
    if existing_round_records:
        if len(existing_round_records) != expected_records:
            raise ValueError(
                "stored match_results for pending evaluation are incomplete or inconsistent; "
                f"expected {expected_records} records for round {round_index}, found {len(existing_round_records)}"
            )
        wins, draws, losses = _counts_from_match_records(existing_round_records)
    else:
        wins, draws, losses, match_records = _evaluate_against_round_zero(
            run_id=run_id,
            round_index=round_index,
            candidate_checkpoint=frozen_checkpoint,
            anchor_checkpoint=paths["anchor_planner"],
            config=config,
        )
        append_match_records(paths["match_results"], match_records)

    if last_rated_round < round_index:
        games_played = wins + draws + losses
        append_rating_point(
            paths["ratings_csv"],
            RatingPoint(
                run_id=run_id,
                round_index=round_index,
                checkpoint_path=str(frozen_checkpoint),
                anchor_checkpoint_path=str(paths["anchor_planner"]),
                metric_name="relative_elo_vs_round0",
                relative_elo_vs_round0=relative_elo_from_record(wins=wins, draws=draws, losses=losses),
                wins=wins,
                draws=draws,
                losses=losses,
                games=games_played,
                score=(wins + 0.5 * draws) / max(1, games_played),
                opening_suite_name=_opening_suite_name(config),
                device=config.device,
                steps=config.steps,
            ),
        )
        last_rated_round = round_index

    write_elo_curve(paths["ratings_csv"], paths["elo_curve"])
    _write_run_state(paths["run_state"], last_rated_round=last_rated_round, pending_eval_round=None)
    return last_rated_round


def _recover_pending_evaluation_if_needed(
    *,
    run_id: str,
    model_config: ModelConfig,
    config: SelfTrainEloRunConfig,
    paths: dict[str, Path],
    device: torch.device,
    completed_rounds: int,
) -> tuple[int, int | None]:
    run_state = _load_run_state(paths["run_state"])
    latest_rated_round = _latest_rated_round(paths["ratings_csv"])
    if run_state.last_rated_round > latest_rated_round:
        raise ValueError(
            "run-state last_rated_round is ahead of ratings.csv; run artifacts are inconsistent"
        )
    pending_round = run_state.pending_eval_round
    if run_state.last_rated_round < latest_rated_round:
        pending_round = pending_round if pending_round is not None and pending_round > latest_rated_round else None
        write_elo_curve(paths["ratings_csv"], paths["elo_curve"])
        _write_run_state(
            paths["run_state"],
            last_rated_round=latest_rated_round,
            pending_eval_round=pending_round,
        )
    if pending_round is None:
        return latest_rated_round, None
    if latest_rated_round >= pending_round:
        write_elo_curve(paths["ratings_csv"], paths["elo_curve"])
        _write_run_state(paths["run_state"], last_rated_round=latest_rated_round, pending_eval_round=None)
        return latest_rated_round, None
    if completed_rounds < pending_round:
        return latest_rated_round, pending_round
    if completed_rounds > pending_round:
        raise ValueError(
            "run-state pending_eval_round is behind checkpoint completed_rounds; cannot safely recover"
        )
    return (
        _finalize_round_evaluation(
            run_id=run_id,
            round_index=pending_round,
            model_config=model_config,
            config=config,
            paths=paths,
            device=device,
            last_rated_round=latest_rated_round,
        ),
        None,
    )


def run_selftrain_elo_run(
    *,
    model_config: ModelConfig,
    config: SelfTrainEloRunConfig,
    resume: bool = False,
) -> dict[str, Any]:
    """Train for ``config.rounds`` self-training rounds, freezing and evaluating after each chunk of ``eval_every`` rounds.

    ``config.rounds`` is the number of training rounds to run in *this* invocation. A fresh run with ``rounds=1``
    finishes at training round 1; resuming with ``rounds=1`` advances from round ``k`` to ``k+1``.
    """
    paths = run_paths(config.run_dir)
    run_dir = paths["run_dir"]
    run_id = _run_id(config)
    dev = torch.device(config.device)

    if not resume:
        _ensure_fresh_run_dir_is_empty(paths)
        _bootstrap_round_zero(model_config=model_config, config=config, paths=paths, run_id=run_id)

    anchor = paths["anchor_planner"]
    if not anchor.is_file():
        raise FileNotFoundError(f"missing anchor checkpoint {anchor}; cannot evaluate or resume")

    probe = load_representation_pretrainer_checkpoint(paths["pretrainer_latest"], device=dev)
    training_state = getattr(probe, "_checkpoint_training_state", None)
    if not isinstance(training_state, dict):
        raise ValueError(
            "pretrainer-latest.pt must contain embedded self-training state (use bootstrap or a valid run checkpoint)"
        )
    initial_completed = int(training_state["completed_rounds"])
    del probe
    last_rated_round, pending_eval_round = _recover_pending_evaluation_if_needed(
        run_id=run_id,
        model_config=model_config,
        config=config,
        paths=paths,
        device=dev,
        completed_rounds=initial_completed,
    )

    loop_template = _loop_config_template(config)
    last_round_index = initial_completed
    remaining = config.rounds

    while remaining > 0:
        if pending_eval_round is not None:
            chunk = min(remaining, pending_eval_round - last_round_index)
            target_round = pending_eval_round
        else:
            chunk = min(config.eval_every, remaining)
            target_round = last_round_index + chunk
        _write_run_state(
            paths["run_state"],
            last_rated_round=last_rated_round,
            pending_eval_round=target_round,
        )
        loop_config = SelfTrainLoopConfig(
            rounds=chunk,
            new_games_per_round=loop_template.new_games_per_round,
            batch_size=loop_template.batch_size,
            max_plies=loop_template.max_plies,
            selector_mode=loop_template.selector_mode,
        )
        records = run_selftrain_loop(
            model_config=model_config,
            loop_config=loop_config,
            pretrainer_checkpoint_path=paths["pretrainer_latest"],
            planner_checkpoint_path=paths["planner_latest"],
            round_metrics_path=paths["training_rounds"],
            device=config.device,
            resume=True,
        )
        remaining -= chunk
        last_round_index = int(records[-1]["round_index"])
        if last_round_index != target_round:
            raise ValueError(
                f"self-train loop ended at round {last_round_index}, expected pending eval round {target_round}"
            )
        last_rated_round = _finalize_round_evaluation(
            run_id=run_id,
            round_index=last_round_index,
            model_config=model_config,
            config=config,
            paths=paths,
            device=dev,
            last_rated_round=last_rated_round,
        )
        pending_eval_round = None

    return {
        "last_round": last_round_index,
        "total_rating_points": len(load_rating_points(paths["ratings_csv"])),
        "run_dir": str(run_dir),
        "initial_completed_rounds": initial_completed,
        "rounds_run": config.rounds,
    }
