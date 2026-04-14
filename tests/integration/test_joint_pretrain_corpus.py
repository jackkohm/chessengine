"""End-to-end: PGN corpus → JointPretrainBatch → joint_pretrain_step metrics."""

import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.game_corpus import GameSource, load_game_corpus
from neuralchessengine.data.joint_corpus import iter_joint_pretrain_batches_from_corpus
from neuralchessengine.pretrain.joint import JointPretrainWeights
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.training.joint_pretrain import joint_pretrain_step
from neuralchessengine.training.train_step import build_optimizer


def test_joint_pretrain_step_cpu_from_pgn_fixture_corpus() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    pgn = repo_root / "tests/fixtures/pgn/human_games.pgn"
    loaded = load_game_corpus(pgn)
    assert loaded.games

    config = ModelConfig()
    batch = next(
        iter(
            iter_joint_pretrain_batches_from_corpus(
                loaded.games,
                batch_size=1,
                history_len=config.history_len,
                mask_probability=0.25,
                seed=7,
                shuffle=False,
                sources={GameSource.HUMAN},
            )
        )
    )

    model = RepresentationPretrainer(config)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    metrics = joint_pretrain_step(
        model,
        optimizer,
        batch,
        device=torch.device("cpu"),
        weights=JointPretrainWeights(),
    )
    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["next_move_loss"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="corpus smoke mirrors CUDA joint pretrain")
def test_run_joint_pretrain_corpus_smoke_returns_metrics() -> None:
    from neuralchessengine.training.joint_pretrain import run_joint_pretrain_corpus_smoke

    repo_root = Path(__file__).resolve().parents[2]
    pgn = repo_root / "tests/fixtures/pgn/human_games.pgn"
    metrics = run_joint_pretrain_corpus_smoke(pgn, num_steps=2, batch_size=1)
    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["next_move_loss"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="corpus smoke script uses CUDA like joint pretrain smoke")
def test_joint_pretrain_corpus_smoke_script_runs() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    pgn = repo_root / "tests/fixtures/pgn/human_games.pgn"
    result = subprocess.run(
        [sys.executable, "scripts/run_joint_pretrain_corpus_smoke.py", "--pgn", str(pgn), "--steps", "1"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "loss" in result.stdout
