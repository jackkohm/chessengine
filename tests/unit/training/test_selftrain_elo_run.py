"""Run-level self-training with anchor Elo evaluation."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralchessengine.config import ModelConfig
from neuralchessengine.eval.elo_history import MatchResultRecord, load_rating_points
from neuralchessengine.training.selftrain_elo_run import (
    SelfTrainEloRunConfig,
    _bootstrap_round_zero,
    _counts_from_match_records,
    _write_run_state,
    run_paths,
    run_selftrain_elo_run,
)
from neuralchessengine.training.selftrain_loop import SelfTrainLoopConfig, run_selftrain_loop


def _tiny_model_config() -> ModelConfig:
    return ModelConfig(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        num_recurrent_steps=2,
        dropout=0.0,
    )


def _stub_eval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid full self-play matches in unit tests; keep checkpoint/orchestration real."""

    def _fake_eval(**_: object) -> tuple[int, int, int, list]:
        return 1, 0, 0, []

    monkeypatch.setattr(
        "neuralchessengine.training.selftrain_elo_run._evaluate_against_round_zero",
        _fake_eval,
    )


def _raise_after_training_eval(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(**_: object) -> tuple[int, int, int, list]:
        raise RuntimeError("boom during evaluation")

    monkeypatch.setattr(
        "neuralchessengine.training.selftrain_elo_run._evaluate_against_round_zero",
        _boom,
    )


def test_run_selftrain_elo_run_bootstraps_round_zero_and_appends_first_eval_point(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_eval(monkeypatch)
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
        opening_move_sequences=((),),
    )

    summary = run_selftrain_elo_run(
        model_config=_tiny_model_config(),
        config=config,
    )

    assert (tmp_path / "planner-round-0000.pt").is_file()
    assert (tmp_path / "planner-round-0001.pt").is_file()
    assert (tmp_path / "elo" / "match_results.jsonl").is_file()
    assert (tmp_path / "elo" / "ratings.csv").is_file()
    assert (tmp_path / "elo" / "elo_curve.png").is_file()
    assert summary["last_round"] == 1


def test_run_selftrain_elo_run_resumes_and_appends_new_rating_point(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_eval(monkeypatch)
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
        opening_move_sequences=((),),
    )
    model_config = _tiny_model_config()

    run_selftrain_elo_run(model_config=model_config, config=config)
    summary = run_selftrain_elo_run(model_config=model_config, config=config, resume=True)

    assert summary["last_round"] == 2
    assert summary["total_rating_points"] == 3  # round 0 + round 1 + round 2


def test_run_selftrain_elo_run_rejects_non_empty_fresh_run_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_eval(monkeypatch)
    (tmp_path / "elo").mkdir(parents=True)
    (tmp_path / "elo" / "ratings.csv").write_text("already here\n", encoding="utf-8")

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
        opening_move_sequences=((),),
    )

    with pytest.raises(ValueError, match="run_dir already contains Elo training artifacts"):
        run_selftrain_elo_run(model_config=_tiny_model_config(), config=config)


def test_run_selftrain_elo_run_resume_recovers_pending_evaluation_before_advancing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
        opening_move_sequences=((),),
    )
    model_config = _tiny_model_config()

    _raise_after_training_eval(monkeypatch)
    with pytest.raises(RuntimeError, match="boom during evaluation"):
        run_selftrain_elo_run(model_config=model_config, config=config)

    _stub_eval(monkeypatch)
    summary = run_selftrain_elo_run(model_config=model_config, config=config, resume=True)

    assert summary["last_round"] == 2
    assert summary["total_rating_points"] == 3  # round 0 + recovered round 1 + round 2


def test_run_selftrain_elo_run_resume_honors_pending_eval_boundary_for_eval_every_two(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_config = _tiny_model_config()
    config = SelfTrainEloRunConfig(
        run_dir=tmp_path,
        rounds=2,
        eval_every=2,
        games=1,
        batch_size=1,
        max_train_plies=4,
        games_per_opening=1,
        max_eval_plies=4,
        device="cpu",
        steps=2,
        opening_move_sequences=((),),
    )
    paths = run_paths(tmp_path)

    _bootstrap_round_zero(model_config=model_config, config=config, paths=paths, run_id=tmp_path.name)
    run_selftrain_loop(
        model_config=model_config,
        loop_config=SelfTrainLoopConfig(
            rounds=1,
            new_games_per_round=1,
            batch_size=1,
            max_plies=4,
            selector_mode="planner",
        ),
        pretrainer_checkpoint_path=paths["pretrainer_latest"],
        planner_checkpoint_path=paths["planner_latest"],
        round_metrics_path=paths["training_rounds"],
        device="cpu",
        resume=True,
    )
    _write_run_state(paths["run_state"], last_rated_round=0, pending_eval_round=2)

    _stub_eval(monkeypatch)
    summary = run_selftrain_elo_run(model_config=model_config, config=config, resume=True)
    rating_points = load_rating_points(paths["ratings_csv"])

    assert summary["last_round"] == 3
    assert [point.round_index for point in rating_points][:2] == [0, 2]


def test_counts_from_match_records_treats_bounded_games_as_draws() -> None:
    records = [
        MatchResultRecord(
            run_id="demo",
            round_index=1,
            opponent_kind="round0_anchor",
            candidate_checkpoint="planner-round-0001.pt",
            opponent_checkpoint="planner-round-0000.pt",
            start_fen="startpos",
            candidate_color="white",
            result="*",
            termination="max_plies",
            ply_count=4,
        )
    ]

    assert _counts_from_match_records(records) == (0, 1, 0)


def test_run_selftrain_elo_run_resume_repairs_stale_run_state_from_ratings_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_eval(monkeypatch)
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
        opening_move_sequences=((),),
    )
    model_config = _tiny_model_config()

    run_selftrain_elo_run(model_config=model_config, config=config)
    paths = run_paths(tmp_path)
    _write_run_state(paths["run_state"], last_rated_round=0, pending_eval_round=1)

    summary = run_selftrain_elo_run(model_config=model_config, config=config, resume=True)
    rating_points = load_rating_points(paths["ratings_csv"])

    assert summary["last_round"] == 2
    assert [point.round_index for point in rating_points] == [0, 1, 2]
