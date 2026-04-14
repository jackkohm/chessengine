"""Multi-round self-training loop orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import torch

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.selfplay import SelfPlayOutcome
from neuralchessengine.training.selfplay_joint import SelfPlayJointTrainRoundResult
from neuralchessengine.training.selftrain_loop import SelfTrainLoopConfig, run_selftrain_loop


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        num_recurrent_steps=2,
        dropout=0.0,
    )


def test_run_selftrain_loop_resume_planner_mode_writes_jsonl_and_latest_checkpoints(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import neuralchessengine.training.selftrain_loop as mod

    cfg = _tiny_config()
    load_calls: list[tuple[Path, str]] = []
    save_pretrainer_calls: list[Path] = []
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

    def fake_load_pretrainer(path: str | Path, *, device: torch.device | str) -> RepresentationPretrainer:
        load_calls.append((Path(path), str(device)))
        return RepresentationPretrainer(cfg)

    def fake_save_pretrainer(
        pretrainer: RepresentationPretrainer,
        path: str | Path,
        *,
        model_config: ModelConfig,
    ) -> None:
        save_pretrainer_calls.append(Path(path))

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

    monkeypatch.setattr(mod, "load_representation_pretrainer_checkpoint", fake_load_pretrainer)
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
        resume=True,
    )

    assert load_calls == [(pretrainer_checkpoint_path, "cpu")]
    assert save_pretrainer_calls == [pretrainer_checkpoint_path, pretrainer_checkpoint_path]
    assert save_planner_calls == [planner_checkpoint_path, planner_checkpoint_path]
    assert len(warm_start_calls) == 4
    assert len(selector_inits) == 2
    assert len(records) == 2

    lines = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert [line["round_index"] for line in lines] == [1, 2]
    assert [line["buffered_games"] for line in lines] == [1, 2]
    assert all(line["selector_mode"] == "planner" for line in lines)
    assert [line["metrics"]["loss"] for line in lines] == [1.0, 2.0]
