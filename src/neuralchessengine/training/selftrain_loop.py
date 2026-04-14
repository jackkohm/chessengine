"""Multi-round self-training over self-play/replay/corpus with runnable planner exports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import chess
import torch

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
from neuralchessengine.selfplay import RecentGamesBuffer, SelfPlayConfig
from neuralchessengine.training.selfplay_joint import (
    BoundedSelfPlayJointConfig,
    SelfPlayJointMixSpec,
    run_selfplay_joint_train_round_detailed,
)
from neuralchessengine.training.train_step import build_optimizer

SelectorMode = Literal["first-legal", "planner"]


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
    learning_rate: float = 1e-3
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
        if self.learning_rate <= 0:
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


def _load_corpus_records(loop_config: SelfTrainLoopConfig) -> tuple[GameCorpusRecord, ...] | None:
    if loop_config.pgn_path is None:
        return None
    records = load_game_corpus(Path(loop_config.pgn_path)).games
    if loop_config.corpus_slots > 0 and not records:
        raise ValueError(f"no corpus games available in {loop_config.pgn_path}")
    return records


def _first_round_has_data(loop_config: SelfTrainLoopConfig) -> bool:
    if loop_config.uses_mix():
        return loop_config.new_games_per_round > 0 or loop_config.corpus_slots > 0
    return loop_config.new_games_per_round > 0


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
    path.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        path.touch(exist_ok=True)
        return
    path.write_text("", encoding="utf-8")


def run_selftrain_loop(
    *,
    model_config: ModelConfig,
    loop_config: SelfTrainLoopConfig,
    pretrainer_checkpoint_path: str | Path,
    planner_checkpoint_path: str | Path,
    round_metrics_path: str | Path,
    device: torch.device | str,
    resume: bool = False,
    joint_weights: JointPretrainWeights | None = None,
) -> list[dict[str, Any]]:
    """Run a bounded self-training loop and keep latest pretrainer/planner checkpoints on disk."""
    dev = torch.device(device) if isinstance(device, str) else device
    if not _first_round_has_data(loop_config):
        raise ValueError(
            "first round cannot sample from an empty replay buffer; set new_games_per_round > 0 "
            "or provide corpus_slots > 0 with a corpus PGN"
        )

    corpus_records = _load_corpus_records(loop_config)
    pretrainer_path = Path(pretrainer_checkpoint_path)
    planner_path = Path(planner_checkpoint_path)
    metrics_path = Path(round_metrics_path)
    _prepare_metrics_file(metrics_path, resume=resume)

    if resume:
        pretrainer = load_representation_pretrainer_checkpoint(pretrainer_path, device=dev)
        active_model_config = getattr(pretrainer, "_checkpoint_model_config", model_config)
    else:
        active_model_config = model_config
        pretrainer = RepresentationPretrainer(active_model_config).to(dev)
        setattr(pretrainer, "_checkpoint_model_config", active_model_config)

    optimizer = build_optimizer(pretrainer, learning_rate=loop_config.learning_rate)
    buffer = RecentGamesBuffer(loop_config.effective_buffer_capacity())
    records: list[dict[str, Any]] = []

    for round_index in range(1, loop_config.rounds + 1):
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
        save_representation_pretrainer_checkpoint(
            pretrainer,
            pretrainer_path,
            model_config=active_model_config,
        )
        _export_latest_planner(
            pretrainer,
            model_config=active_model_config,
            planner_checkpoint_path=planner_path,
        )
        record = _round_record(
            round_index=round_index,
            loop_config=loop_config,
            train_config=train_config,
            buffered_games=len(buffer),
            metrics=result.metrics,
            mix_meta=result.mix_meta,
            pretrainer_checkpoint_path=pretrainer_path,
            planner_checkpoint_path=planner_path,
        )
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record))
            handle.write("\n")
        records.append(record)

    return records
