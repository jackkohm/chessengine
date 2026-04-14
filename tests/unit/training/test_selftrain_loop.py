"""Multi-round self-training loop orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import pytest
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.selfplay import SelfPlayOutcome
from neuralchessengine.training.selfplay_joint import SelfPlayJointTrainRoundResult
from neuralchessengine.training.selftrain_loop import SelfTrainLoopConfig, run_selftrain_loop
from neuralchessengine.training.train_step import build_optimizer


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        num_recurrent_steps=2,
        dropout=0.0,
    )


def test_run_selftrain_loop_planner_mode_writes_jsonl_and_latest_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neuralchessengine.training.selftrain_loop as mod

    cfg = _tiny_config()
    save_pretrainer_calls: list[tuple[Path, int]] = []
    save_planner_calls: list[Path] = []
    warm_start_calls: list[RepresentationPretrainer] = []
    selector_inits: list[dict[str, object]] = []
    round_calls: list[int] = []
    fixed_outcome = SelfPlayOutcome(
        history=GameHistory(start_fen=chess.STARTING_FEN, moves=("e2e4", "e7e5")),
        result="*",
        termination="max_plies",
        ply_count=2,
    )

    class FakeModelMoveSelector:
        def __init__(
            self,
            planner,
            *,
            device: torch.device,
            max_recurrent_steps: int,
            history_len: int,
            use_research_microplan: bool = False,
            post_microplan_refinement_steps: int = 0,
        ) -> None:
            selector_inits.append(
                {
                    "planner": planner,
                    "device": device,
                    "max_recurrent_steps": max_recurrent_steps,
                    "history_len": history_len,
                    "use_research_microplan": use_research_microplan,
                    "post_microplan_refinement_steps": post_microplan_refinement_steps,
                }
            )

        def select_move(self, board: chess.Board) -> str:
            return min(move.uci() for move in board.legal_moves)

    def fake_save_pretrainer(
        pretrainer: RepresentationPretrainer,
        path: str | Path,
        *,
        model_config: ModelConfig,
        training_state: dict[str, object] | None = None,
    ) -> None:
        assert training_state is not None
        save_pretrainer_calls.append((Path(path), int(training_state["completed_rounds"])))

    def fake_warm_start(
        pretrainer: RepresentationPretrainer,
        *,
        model_config: ModelConfig,
    ) -> object:
        warm_start_calls.append(pretrainer)
        return object()

    def fake_save_planner(planner, path: str | Path, *, model_config: ModelConfig) -> None:
        save_planner_calls.append(Path(path))

    def fake_run_round(
        model,
        optimizer,
        buffer,
        white,
        black,
        *,
        joint_weights,
        device,
        model_config,
        train_config,
    ) -> SelfPlayJointTrainRoundResult:
        round_index = len(round_calls) + 1
        round_calls.append(round_index)
        assert isinstance(white, FakeModelMoveSelector)
        assert isinstance(black, FakeModelMoveSelector)
        buffer.push(fixed_outcome)
        return SelfPlayJointTrainRoundResult(
            metrics={"loss": float(round_index), "masked_square_loss": 0.5},
            mix_meta=None,
        )

    monkeypatch.setattr(mod, "save_representation_pretrainer_checkpoint", fake_save_pretrainer)
    monkeypatch.setattr(mod, "warm_start_recurrent_planner_from_pretrainer", fake_warm_start)
    monkeypatch.setattr(mod, "save_recurrent_planner_checkpoint", fake_save_planner)
    monkeypatch.setattr(mod, "ModelMoveSelector", FakeModelMoveSelector)
    monkeypatch.setattr(mod, "run_selfplay_joint_train_round_detailed", fake_run_round)

    metrics_path = tmp_path / "rounds.jsonl"
    pretrainer_checkpoint_path = tmp_path / "pretrainer.pt"
    planner_checkpoint_path = tmp_path / "planner.pt"
    loop_config = SelfTrainLoopConfig(
        rounds=2,
        new_games_per_round=1,
        batch_size=1,
        max_plies=8,
        selector_mode="planner",
        mask_probability=0.0,
        learning_rate=1e-3,
    )

    records = run_selftrain_loop(
        model_config=cfg,
        loop_config=loop_config,
        pretrainer_checkpoint_path=pretrainer_checkpoint_path,
        planner_checkpoint_path=planner_checkpoint_path,
        round_metrics_path=metrics_path,
        device=torch.device("cpu"),
        resume=False,
    )

    assert save_pretrainer_calls == [
        (pretrainer_checkpoint_path, 1),
        (pretrainer_checkpoint_path, 2),
    ]
    assert save_planner_calls == [planner_checkpoint_path, planner_checkpoint_path]
    assert len(warm_start_calls) == 4
    assert len(selector_inits) == 2
    assert len(records) == 2

    lines = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert [line["round_index"] for line in lines] == [1, 2]
    assert [line["buffered_games"] for line in lines] == [1, 2]
    assert all(line["selector_mode"] == "planner" for line in lines)
    assert [line["metrics"]["loss"] for line in lines] == [1.0, 2.0]
    assert all(line["effective_model_config"]["d_model"] == cfg.d_model for line in lines)


def test_run_selftrain_loop_rejects_mixed_replay_round_without_fresh_or_restored_buffer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neuralchessengine.training.selftrain_loop as mod

    def fail_if_called(*args, **kwargs) -> None:
        raise AssertionError("mixed round should fail before training starts")

    monkeypatch.setattr(mod, "run_selfplay_joint_train_round_detailed", fail_if_called)

    loop_config = SelfTrainLoopConfig(
        rounds=1,
        new_games_per_round=0,
        batch_size=1,
        replay_slots=1,
        corpus_slots=1,
        pgn_path=Path("tests/fixtures/pgn/human_games.pgn"),
        max_plies=8,
        selector_mode="first-legal",
        mask_probability=0.0,
        learning_rate=1e-3,
    )

    with pytest.raises(
        ValueError,
        match="first mixed round cannot sample replay slots from an empty replay buffer",
    ):
        run_selftrain_loop(
            model_config=_tiny_config(),
            loop_config=loop_config,
            pretrainer_checkpoint_path=tmp_path / "pretrainer.pt",
            planner_checkpoint_path=tmp_path / "planner.pt",
            round_metrics_path=tmp_path / "rounds.jsonl",
            device=torch.device("cpu"),
            resume=False,
        )


def test_run_selftrain_loop_resume_restores_buffer_round_numbers_and_seed_progression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neuralchessengine.training.selftrain_loop as mod

    cfg = _tiny_config()
    restored_pretrainer = RepresentationPretrainer(cfg)
    optimizer_state = build_optimizer(restored_pretrainer, learning_rate=1e-3).state_dict()
    restored_outcome = SelfPlayOutcome(
        history=GameHistory(start_fen=chess.STARTING_FEN, moves=("e2e4", "e7e5")),
        result="*",
        termination="max_plies",
        ply_count=2,
    )
    setattr(restored_pretrainer, "_checkpoint_model_config", cfg)
    setattr(
        restored_pretrainer,
        "_checkpoint_training_state",
        {
            "format_version": 1,
            "completed_rounds": 1,
            "buffer_capacity": 8,
            "recent_games": [
                {
                    "history": {
                        "start_fen": restored_outcome.history.start_fen,
                        "moves": list(restored_outcome.history.moves),
                    },
                    "result": restored_outcome.result,
                    "termination": restored_outcome.termination,
                    "ply_count": restored_outcome.ply_count,
                }
            ],
            "optimizer_state_dict": optimizer_state,
        },
    )

    captured: dict[str, object] = {}

    def fake_load_pretrainer(path: str | Path, *, device: torch.device | str) -> RepresentationPretrainer:
        captured["load"] = (Path(path), str(device))
        return restored_pretrainer

    def fake_save_pretrainer(
        pretrainer: RepresentationPretrainer,
        path: str | Path,
        *,
        model_config: ModelConfig,
        training_state: dict[str, object] | None = None,
    ) -> None:
        captured["saved_training_state"] = training_state

    def fake_export_latest_planner(*args, **kwargs) -> None:
        captured["exported"] = True

    def fake_run_round(
        model,
        optimizer,
        buffer,
        white,
        black,
        *,
        joint_weights,
        device,
        model_config,
        train_config,
    ) -> SelfPlayJointTrainRoundResult:
        captured["buffer_len_before"] = len(buffer)
        captured["sampling_seed"] = train_config.sampling_seed
        captured["replay_sampling_seed"] = train_config.replay_sampling_seed
        captured["joint_batch_seed"] = train_config.joint_batch_seed
        return SelfPlayJointTrainRoundResult(
            metrics={"loss": 2.0, "masked_square_loss": 0.25},
            mix_meta=None,
        )

    monkeypatch.setattr(mod, "load_representation_pretrainer_checkpoint", fake_load_pretrainer)
    monkeypatch.setattr(mod, "save_representation_pretrainer_checkpoint", fake_save_pretrainer)
    monkeypatch.setattr(mod, "_export_latest_planner", fake_export_latest_planner)
    monkeypatch.setattr(mod, "run_selfplay_joint_train_round_detailed", fake_run_round)

    metrics_path = tmp_path / "rounds.jsonl"
    metrics_path.write_text(json.dumps({"round_index": 1}) + "\n", encoding="utf-8")
    loop_config = SelfTrainLoopConfig(
        rounds=1,
        new_games_per_round=0,
        batch_size=1,
        replay_slots=1,
        max_plies=8,
        selector_mode="first-legal",
        mask_probability=0.0,
        learning_rate=1e-3,
    )

    records = run_selftrain_loop(
        model_config=cfg,
        loop_config=loop_config,
        pretrainer_checkpoint_path=tmp_path / "pretrainer.pt",
        planner_checkpoint_path=tmp_path / "planner.pt",
        round_metrics_path=metrics_path,
        device=torch.device("cpu"),
        resume=True,
    )

    assert captured["load"] == (tmp_path / "pretrainer.pt", "cpu")
    assert captured["buffer_len_before"] == 1
    assert captured["sampling_seed"] == 1
    assert captured["replay_sampling_seed"] == 1
    assert captured["joint_batch_seed"] == 2
    assert captured["exported"] is True
    assert records[0]["round_index"] == 2
    assert records[0]["effective_model_config"]["num_recurrent_steps"] == cfg.num_recurrent_steps

    saved_training_state = captured["saved_training_state"]
    assert saved_training_state is not None
    assert saved_training_state["completed_rounds"] == 2
    assert saved_training_state["buffer_capacity"] == 8
    assert len(saved_training_state["recent_games"]) == 1

    lines = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert [line["round_index"] for line in lines] == [1, 2]


def test_run_selftrain_loop_resume_applies_requested_learning_rate_and_records_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neuralchessengine.training.selftrain_loop as mod

    cfg = _tiny_config()
    restored_pretrainer = RepresentationPretrainer(cfg)
    checkpoint_optimizer = build_optimizer(restored_pretrainer, learning_rate=5e-4)
    checkpoint_optimizer_state = checkpoint_optimizer.state_dict()
    setattr(restored_pretrainer, "_checkpoint_model_config", cfg)
    setattr(
        restored_pretrainer,
        "_checkpoint_training_state",
        {
            "format_version": 1,
            "completed_rounds": 1,
            "buffer_capacity": 8,
            "recent_games": [
                {
                    "history": {
                        "start_fen": chess.STARTING_FEN,
                        "moves": ["e2e4", "e7e5"],
                    },
                    "result": "*",
                    "termination": "max_plies",
                    "ply_count": 2,
                }
            ],
            "optimizer_state_dict": checkpoint_optimizer_state,
        },
    )

    captured: dict[str, object] = {}

    def fake_load_pretrainer(path: str | Path, *, device: torch.device | str) -> RepresentationPretrainer:
        return restored_pretrainer

    def fake_save_pretrainer(
        pretrainer: RepresentationPretrainer,
        path: str | Path,
        *,
        model_config: ModelConfig,
        training_state: dict[str, object] | None = None,
    ) -> None:
        captured["saved_training_state"] = training_state

    def fake_export_latest_planner(*args, **kwargs) -> None:
        return None

    def fake_run_round(
        model,
        optimizer,
        buffer,
        white,
        black,
        *,
        joint_weights,
        device,
        model_config,
        train_config,
    ) -> SelfPlayJointTrainRoundResult:
        captured["effective_lr_during_round"] = optimizer.param_groups[0]["lr"]
        return SelfPlayJointTrainRoundResult(
            metrics={"loss": 1.5, "masked_square_loss": 0.25},
            mix_meta=None,
        )

    monkeypatch.setattr(mod, "load_representation_pretrainer_checkpoint", fake_load_pretrainer)
    monkeypatch.setattr(mod, "save_representation_pretrainer_checkpoint", fake_save_pretrainer)
    monkeypatch.setattr(mod, "_export_latest_planner", fake_export_latest_planner)
    monkeypatch.setattr(mod, "run_selfplay_joint_train_round_detailed", fake_run_round)

    loop_config = SelfTrainLoopConfig(
        rounds=1,
        new_games_per_round=0,
        batch_size=1,
        replay_slots=1,
        max_plies=8,
        selector_mode="first-legal",
        mask_probability=0.0,
        learning_rate=2.5e-4,
    )

    records = run_selftrain_loop(
        model_config=cfg,
        loop_config=loop_config,
        pretrainer_checkpoint_path=tmp_path / "pretrainer.pt",
        planner_checkpoint_path=tmp_path / "planner.pt",
        round_metrics_path=tmp_path / "rounds.jsonl",
        device=torch.device("cpu"),
        resume=True,
    )

    assert captured["effective_lr_during_round"] == pytest.approx(2.5e-4)
    saved_training_state = captured["saved_training_state"]
    assert saved_training_state is not None
    assert saved_training_state["optimizer_state_dict"]["param_groups"][0]["lr"] == pytest.approx(2.5e-4)
    assert records[0]["effective_learning_rates"] == pytest.approx([2.5e-4])
