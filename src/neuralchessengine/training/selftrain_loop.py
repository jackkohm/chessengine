"""Multi-round self-training over self-play/replay/corpus with runnable planner exports."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import chess
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.game_corpus import GameCorpusRecord, load_game_corpus
from neuralchessengine.pretrain.checkpoint import (
    load_representation_pretrainer_checkpoint,
    save_representation_pretrainer_checkpoint,
    warm_start_recurrent_planner_from_pretrainer,
)
from neuralchessengine.pretrain.joint import JointPretrainWeights
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.runtime.engine_move_selector import ModelMoveSelector
from neuralchessengine.runtime.planner_checkpoint import save_recurrent_planner_checkpoint
from neuralchessengine.selfplay import RecentGamesBuffer, SelfPlayConfig, SelfPlayOutcome
from neuralchessengine.training.selfplay_joint import (
    BoundedSelfPlayJointConfig,
    SelfPlayJointMixSpec,
    run_selfplay_joint_train_round_detailed,
)
from neuralchessengine.training.train_step import build_optimizer

SelectorMode = Literal["first-legal", "planner"]
TRAINING_STATE_FORMAT_VERSION = 1
DEFAULT_LEARNING_RATE = 1e-3


class FirstLegalMove:
    """Deterministic bootstrap selector used when not self-playing with the model yet."""

    def select_move(self, board: chess.Board) -> str:
        return min(move.uci() for move in board.legal_moves)


@dataclass(frozen=True)
class SelfTrainLoopConfig:
    rounds: int = 1
    new_games_per_round: int = 1
    batch_size: int = 1
    max_plies: int = 16
    mask_probability: float = 0.1
    selector_mode: SelectorMode = "first-legal"
    learning_rate: float | None = None
    sampling_seed: int = 0
    joint_batch_seed: int = 1
    replay_sampling_seed: int | None = None
    corpus_sampling_seed: int | None = None
    buffer_capacity: int | None = None
    start_fen: str = chess.STARTING_FEN
    replay_slots: int = 0
    corpus_slots: int = 0
    pgn_path: str | Path | None = None

    def __post_init__(self) -> None:
        if self.rounds < 1:
            raise ValueError("rounds must be at least 1")
        if self.new_games_per_round < 0:
            raise ValueError("new_games_per_round must be non-negative")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.max_plies < 0:
            raise ValueError("max_plies must be non-negative")
        if not 0.0 <= self.mask_probability <= 1.0:
            raise ValueError("mask_probability must be in [0, 1]")
        if self.learning_rate is not None and self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.buffer_capacity is not None and self.buffer_capacity < 1:
            raise ValueError("buffer_capacity must be at least 1")
        if self.replay_slots < 0 or self.corpus_slots < 0:
            raise ValueError("replay_slots and corpus_slots must be non-negative")
        if self.selector_mode not in ("first-legal", "planner"):
            raise ValueError("selector_mode must be 'first-legal' or 'planner'")
        if self.corpus_slots > 0 and self.pgn_path is None:
            raise ValueError("pgn_path is required when corpus_slots > 0")
        if self.uses_mix() and self.new_games_per_round + self.replay_slots + self.corpus_slots < 1:
            raise ValueError("mixed self-training must include at least one batch slot")

    def uses_mix(self) -> bool:
        return self.replay_slots > 0 or self.corpus_slots > 0

    def effective_batch_size(self) -> int:
        if self.uses_mix():
            return self.new_games_per_round + self.replay_slots + self.corpus_slots
        return self.batch_size

    def effective_buffer_capacity(self) -> int:
        if self.buffer_capacity is not None:
            return self.buffer_capacity
        return max(8, self.effective_batch_size() * 8, max(self.new_games_per_round, 1) * 8)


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
        suffix=".txt",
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


def _serialize_outcome(outcome: SelfPlayOutcome) -> dict[str, Any]:
    return {
        "history": {
            "start_fen": outcome.history.start_fen,
            "moves": list(outcome.history.moves),
        },
        "result": outcome.result,
        "termination": outcome.termination,
        "ply_count": outcome.ply_count,
    }


def _outcome_from_mapping(raw: object) -> SelfPlayOutcome:
    if not isinstance(raw, Mapping):
        raise ValueError(f"training_state recent_games entries must be mappings, got {type(raw).__name__}")
    raw_history = raw.get("history")
    if not isinstance(raw_history, Mapping):
        raise ValueError("training_state recent_games history must be a mapping")
    start_fen = raw_history.get("start_fen")
    raw_moves = raw_history.get("moves")
    result = raw.get("result")
    termination = raw.get("termination")
    ply_count = raw.get("ply_count")
    if not isinstance(start_fen, str):
        raise ValueError("training_state recent_games history.start_fen must be a string")
    if not isinstance(raw_moves, (list, tuple)) or not all(isinstance(move, str) for move in raw_moves):
        raise ValueError("training_state recent_games history.moves must be a list of UCI strings")
    if not isinstance(result, str) or not isinstance(termination, str):
        raise ValueError("training_state recent_games result/termination must be strings")
    if not isinstance(ply_count, int) or ply_count < 0:
        raise ValueError("training_state recent_games ply_count must be a non-negative integer")
    return SelfPlayOutcome(
        history=GameHistory(start_fen=start_fen, moves=tuple(raw_moves)),
        result=result,
        termination=termination,
        ply_count=ply_count,
    )


def _serialize_training_state(
    *,
    completed_rounds: int,
    buffer: RecentGamesBuffer,
    buffer_capacity: int,
    optimizer,
) -> dict[str, Any]:
    return {
        "format_version": TRAINING_STATE_FORMAT_VERSION,
        "completed_rounds": completed_rounds,
        "buffer_capacity": buffer_capacity,
        "recent_games": [_serialize_outcome(outcome) for outcome in buffer.as_tuple()],
        "optimizer_state_dict": optimizer.state_dict(),
    }


def _optimizer_learning_rates(optimizer) -> list[float]:
    return [float(group["lr"]) for group in optimizer.param_groups]


def _set_optimizer_learning_rate(optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def _initial_learning_rate(loop_config: SelfTrainLoopConfig) -> float:
    return loop_config.learning_rate if loop_config.learning_rate is not None else DEFAULT_LEARNING_RATE


def _restore_training_state(
    pretrainer: RepresentationPretrainer,
    *,
    loop_config: SelfTrainLoopConfig,
    optimizer,
) -> tuple[int, RecentGamesBuffer, int]:
    raw_state = getattr(pretrainer, "_checkpoint_training_state", None)
    if raw_state is None:
        raise ValueError(
            "resume requires a representation pretrainer checkpoint with embedded self-training state"
        )
    if not isinstance(raw_state, Mapping):
        raise ValueError(
            f"checkpoint training_state must be a mapping, got {type(raw_state).__name__}"
        )

    version = raw_state.get("format_version")
    if version != TRAINING_STATE_FORMAT_VERSION:
        raise ValueError(
            "Unsupported self-training state format_version "
            f"(got {version!r}, expected {TRAINING_STATE_FORMAT_VERSION})"
        )

    completed_rounds = raw_state.get("completed_rounds")
    if not isinstance(completed_rounds, int) or completed_rounds < 0:
        raise ValueError("checkpoint training_state.completed_rounds must be a non-negative integer")

    raw_buffer_capacity = raw_state.get("buffer_capacity")
    if not isinstance(raw_buffer_capacity, int) or raw_buffer_capacity < 1:
        raise ValueError("checkpoint training_state.buffer_capacity must be a positive integer")

    raw_recent_games = raw_state.get("recent_games")
    if not isinstance(raw_recent_games, (list, tuple)):
        raise ValueError("checkpoint training_state.recent_games must be a list")

    buffer_capacity = max(loop_config.effective_buffer_capacity(), raw_buffer_capacity, len(raw_recent_games) or 1)
    buffer = RecentGamesBuffer(buffer_capacity)
    for raw_game in raw_recent_games:
        buffer.push(_outcome_from_mapping(raw_game))

    raw_optimizer_state = raw_state.get("optimizer_state_dict")
    if raw_optimizer_state is None:
        raise ValueError("checkpoint training_state is missing optimizer_state_dict")
    try:
        optimizer.load_state_dict(raw_optimizer_state)
    except ValueError as exc:
        raise ValueError(f"checkpoint training_state has incompatible optimizer_state_dict: {exc}") from exc

    return completed_rounds, buffer, buffer_capacity


def _validate_resume_model_config(
    checkpoint_model_config: ModelConfig,
    *,
    requested_model_config: ModelConfig | None,
    model_config_overrides: Mapping[str, Any] | None,
) -> None:
    if requested_model_config is not None and requested_model_config != checkpoint_model_config:
        raise ValueError(
            "Requested model_config does not match resume checkpoint model_config."
        )
    if not model_config_overrides:
        return
    mismatches: list[str] = []
    for key, value in model_config_overrides.items():
        checkpoint_value = getattr(checkpoint_model_config, key)
        if checkpoint_value != value:
            mismatches.append(f"{key}={value!r} (checkpoint has {checkpoint_value!r})")
    if mismatches:
        raise ValueError(
            "Requested model config does not match resume checkpoint: "
            + ", ".join(mismatches)
        )


def _load_corpus_records(loop_config: SelfTrainLoopConfig) -> tuple[GameCorpusRecord, ...] | None:
    if loop_config.pgn_path is None:
        return None
    records = load_game_corpus(Path(loop_config.pgn_path)).games
    if loop_config.corpus_slots > 0 and not records:
        raise ValueError(f"no corpus games available in {loop_config.pgn_path}")
    return records


def _first_round_has_data(
    loop_config: SelfTrainLoopConfig,
    *,
    restored_buffer_size: int,
) -> bool:
    if loop_config.uses_mix():
        replay_ready = loop_config.new_games_per_round > 0 or restored_buffer_size > 0
        if loop_config.replay_slots > 0 and not replay_ready:
            return False
        return (
            loop_config.new_games_per_round > 0
            or loop_config.corpus_slots > 0
            or restored_buffer_size > 0
        )
    return loop_config.new_games_per_round > 0 or restored_buffer_size > 0


def _first_round_data_error(loop_config: SelfTrainLoopConfig, *, restored_buffer_size: int) -> str:
    if (
        loop_config.uses_mix()
        and loop_config.replay_slots > 0
        and loop_config.new_games_per_round == 0
        and restored_buffer_size == 0
    ):
        return (
            "first mixed round cannot sample replay slots from an empty replay buffer; "
            "set new_games_per_round > 0 or resume from a checkpoint with replay data"
        )
    return (
        "first round cannot sample from an empty replay buffer; "
        "set new_games_per_round > 0 or resume from a checkpoint with replay data"
    )


def _build_round_train_config(
    loop_config: SelfTrainLoopConfig,
    *,
    round_index: int,
    corpus_records: tuple[GameCorpusRecord, ...] | None,
) -> BoundedSelfPlayJointConfig:
    offset = round_index - 1
    mix = (
        SelfPlayJointMixSpec(
            fresh_slots=loop_config.new_games_per_round,
            replay_slots=loop_config.replay_slots,
            corpus_slots=loop_config.corpus_slots,
        )
        if loop_config.uses_mix()
        else None
    )
    replay_sampling_seed = None
    corpus_sampling_seed = None
    if mix is not None:
        base_replay_seed = (
            loop_config.replay_sampling_seed
            if loop_config.replay_sampling_seed is not None
            else loop_config.sampling_seed
        )
        base_corpus_seed = (
            loop_config.corpus_sampling_seed
            if loop_config.corpus_sampling_seed is not None
            else loop_config.sampling_seed + 1
        )
        replay_sampling_seed = base_replay_seed + offset
        corpus_sampling_seed = base_corpus_seed + offset

    return BoundedSelfPlayJointConfig(
        new_games_per_round=loop_config.new_games_per_round,
        batch_size=loop_config.effective_batch_size(),
        mask_probability=loop_config.mask_probability,
        sampling_seed=loop_config.sampling_seed + offset,
        joint_batch_seed=loop_config.joint_batch_seed + offset,
        self_play_config=SelfPlayConfig(start_fen=loop_config.start_fen, max_plies=loop_config.max_plies),
        mix=mix,
        corpus_records=corpus_records,
        replay_sampling_seed=replay_sampling_seed,
        corpus_sampling_seed=corpus_sampling_seed,
    )


def _build_selectors(
    pretrainer: RepresentationPretrainer,
    *,
    model_config: ModelConfig,
    selector_mode: SelectorMode,
    device: torch.device,
    need_fresh_selfplay: bool,
) -> tuple[object, object]:
    if not need_fresh_selfplay or selector_mode == "first-legal":
        selector = FirstLegalMove()
        return selector, selector

    planner = warm_start_recurrent_planner_from_pretrainer(pretrainer, model_config=model_config)
    selector = ModelMoveSelector(
        planner,
        device=device,
        max_recurrent_steps=model_config.num_recurrent_steps,
        history_len=model_config.history_len,
    )
    return selector, selector


def _export_latest_planner(
    pretrainer: RepresentationPretrainer,
    *,
    model_config: ModelConfig,
    planner_checkpoint_path: Path,
) -> None:
    planner = warm_start_recurrent_planner_from_pretrainer(pretrainer, model_config=model_config)
    save_recurrent_planner_checkpoint(planner, planner_checkpoint_path, model_config=model_config)


def _round_record(
    *,
    round_index: int,
    loop_config: SelfTrainLoopConfig,
    train_config: BoundedSelfPlayJointConfig,
    active_model_config: ModelConfig,
    optimizer,
    buffered_games: int,
    metrics: dict[str, float],
    mix_meta: object | None,
    pretrainer_checkpoint_path: Path,
    planner_checkpoint_path: Path,
) -> dict[str, Any]:
    return {
        "round_index": round_index,
        "selector_mode": loop_config.selector_mode,
        "buffered_games": buffered_games,
        "batch_size": train_config.batch_size,
        "new_games_per_round": train_config.new_games_per_round,
        "effective_model_config": asdict(active_model_config),
        "effective_learning_rates": _optimizer_learning_rates(optimizer),
        "train_seeds": {
            "sampling_seed": train_config.sampling_seed,
            "joint_batch_seed": train_config.joint_batch_seed,
            "replay_sampling_seed": train_config.replay_sampling_seed,
            "corpus_sampling_seed": train_config.corpus_sampling_seed,
        },
        "metrics": metrics,
        "mix_meta": asdict(mix_meta) if mix_meta is not None else None,
        "pretrainer_checkpoint": str(pretrainer_checkpoint_path),
        "planner_checkpoint": str(planner_checkpoint_path),
    }


def _prepare_metrics_file(path: Path, *, resume: bool) -> None:
    if resume:
        if not path.exists():
            _atomic_write_text(path, "")
        return
    _atomic_write_text(path, "")


def _append_round_record(path: Path, record: Mapping[str, Any]) -> None:
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    _atomic_write_text(path, existing + json.dumps(dict(record)) + "\n")


def run_selftrain_loop(
    *,
    model_config: ModelConfig | None,
    loop_config: SelfTrainLoopConfig,
    pretrainer_checkpoint_path: str | Path,
    planner_checkpoint_path: str | Path,
    round_metrics_path: str | Path,
    device: torch.device | str,
    resume: bool = False,
    joint_weights: JointPretrainWeights | None = None,
    model_config_overrides: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run a bounded self-training loop and keep latest pretrainer/planner checkpoints on disk."""
    dev = torch.device(device) if isinstance(device, str) else device
    corpus_records = _load_corpus_records(loop_config)
    pretrainer_path = Path(pretrainer_checkpoint_path)
    planner_path = Path(planner_checkpoint_path)
    metrics_path = Path(round_metrics_path)
    _prepare_metrics_file(metrics_path, resume=resume)

    if resume:
        pretrainer = load_representation_pretrainer_checkpoint(pretrainer_path, device=dev)
        checkpoint_model_config = getattr(pretrainer, "_checkpoint_model_config", None)
        if not isinstance(checkpoint_model_config, ModelConfig):
            raise ValueError("resume checkpoint is missing embedded model_config")
        _validate_resume_model_config(
            checkpoint_model_config,
            requested_model_config=model_config,
            model_config_overrides=model_config_overrides,
        )
        active_model_config = checkpoint_model_config
        optimizer = build_optimizer(pretrainer, learning_rate=_initial_learning_rate(loop_config))
        completed_rounds, buffer, buffer_capacity = _restore_training_state(
            pretrainer,
            loop_config=loop_config,
            optimizer=optimizer,
        )
        if loop_config.learning_rate is not None:
            _set_optimizer_learning_rate(optimizer, loop_config.learning_rate)
    else:
        active_model_config = model_config or ModelConfig()
        pretrainer = RepresentationPretrainer(active_model_config).to(dev)
        setattr(pretrainer, "_checkpoint_model_config", active_model_config)
        optimizer = build_optimizer(pretrainer, learning_rate=_initial_learning_rate(loop_config))
        buffer_capacity = loop_config.effective_buffer_capacity()
        buffer = RecentGamesBuffer(buffer_capacity)
        completed_rounds = 0

    if not _first_round_has_data(loop_config, restored_buffer_size=len(buffer)):
        raise ValueError(_first_round_data_error(loop_config, restored_buffer_size=len(buffer)))

    records: list[dict[str, Any]] = []

    for local_round_index in range(1, loop_config.rounds + 1):
        round_index = completed_rounds + local_round_index
        train_config = _build_round_train_config(
            loop_config,
            round_index=round_index,
            corpus_records=corpus_records,
        )
        white, black = _build_selectors(
            pretrainer,
            model_config=active_model_config,
            selector_mode=loop_config.selector_mode,
            device=dev,
            need_fresh_selfplay=train_config.new_games_per_round > 0,
        )
        result = run_selfplay_joint_train_round_detailed(
            pretrainer,
            optimizer,
            buffer,
            white,
            black,
            joint_weights=joint_weights,
            device=dev,
            model_config=active_model_config,
            train_config=train_config,
        )
        record = _round_record(
            round_index=round_index,
            loop_config=loop_config,
            train_config=train_config,
            active_model_config=active_model_config,
            optimizer=optimizer,
            buffered_games=len(buffer),
            metrics=result.metrics,
            mix_meta=result.mix_meta,
            pretrainer_checkpoint_path=pretrainer_path,
            planner_checkpoint_path=planner_path,
        )
        training_state = _serialize_training_state(
            completed_rounds=round_index,
            buffer=buffer,
            buffer_capacity=buffer_capacity,
            optimizer=optimizer,
        )
        save_representation_pretrainer_checkpoint(
            pretrainer,
            pretrainer_path,
            model_config=active_model_config,
            training_state=training_state,
        )
        _export_latest_planner(
            pretrainer,
            model_config=active_model_config,
            planner_checkpoint_path=planner_path,
        )
        _append_round_record(metrics_path, record)
        records.append(record)

    return records
