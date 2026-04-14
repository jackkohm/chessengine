"""Smoke the watch-play CLI with tiny on-disk planner checkpoints."""

from __future__ import annotations

import re
import subprocess
import sys
from io import StringIO
from pathlib import Path

import chess
import chess.pgn
import pytest
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.planner_checkpoint import save_recurrent_planner_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        num_recurrent_steps=3,
        dropout=0.0,
    )


def _write_checkpoint(path: Path, *, seed: int) -> None:
    cfg = _tiny_config()
    torch.manual_seed(seed)
    planner = RecurrentPlanner(cfg)
    save_recurrent_planner_checkpoint(planner, path, model_config=cfg)


def test_play_model_match_script_with_shared_checkpoint_outputs_move_log_and_pgn(tmp_path: Path) -> None:
    ckpt = tmp_path / "shared.pt"
    _write_checkpoint(ckpt, seed=1)

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "play_model_match.py"),
            "--checkpoint",
            str(ckpt),
            "--device",
            "cpu",
            "--steps",
            "2",
            "--max-plies",
            "2",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    out = proc.stdout
    assert "Move log:" in out
    assert re.search(r"^1\. .+ \([a-h][1-8][a-h][1-8][qrbn]?\)$", out, re.MULTILINE)
    assert re.search(r"^1\.\.\. .+ \([a-h][1-8][a-h][1-8][qrbn]?\)$", out, re.MULTILINE)
    assert "Result: *" in out
    assert "Termination: max_plies" in out
    assert "PGN:\n" in out

    pgn_text = out.split("PGN:\n", 1)[1]
    game = chess.pgn.read_game(StringIO(pgn_text))
    assert game is not None
    assert game.headers["White"] == "shared"
    assert game.headers["Black"] == "shared"
    assert game.headers["Result"] == "*"
    assert len(list(game.mainline_moves())) == 2


def test_play_model_match_script_accepts_side_specific_checkpoints_steps_and_fen(
    tmp_path: Path,
) -> None:
    white_ckpt = tmp_path / "white" / "planner.pt"
    black_ckpt = tmp_path / "black" / "planner.pt"
    _write_checkpoint(white_ckpt, seed=2)
    _write_checkpoint(black_ckpt, seed=3)
    start_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "play_model_match.py"),
            "--white-checkpoint",
            str(white_ckpt),
            "--black-checkpoint",
            str(black_ckpt),
            "--device",
            "cpu",
            "--white-steps",
            "1",
            "--black-steps",
            "2",
            "--max-plies",
            "1",
            "--fen",
            start_fen,
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    out = proc.stdout
    assert "White: white/planner" in out
    assert "Black: black/planner" in out
    assert re.search(r"^1\.\.\. .+ \([a-h][1-8][a-h][1-8][qrbn]?\)$", out, re.MULTILINE)
    assert "Result: *" in out
    assert "Termination: max_plies" in out

    pgn_text = out.split("PGN:\n", 1)[1]
    game = chess.pgn.read_game(StringIO(pgn_text))
    assert game is not None
    assert game.headers["White"] == "white/planner"
    assert game.headers["Black"] == "black/planner"
    assert game.headers["SetUp"] == "1"
    assert game.headers["FEN"] == start_fen
    assert game.headers["Result"] == "*"
    assert len(list(game.mainline_moves())) == 1


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ["--checkpoint", "missing.pt"],
            "Planner checkpoint not found:",
        ),
        (
            ["--checkpoint", "shared.pt", "--device", "not-a-real-device"],
            "Invalid device string:",
        ),
    ],
)
def test_play_model_match_script_reports_operator_errors_without_traceback(
    tmp_path: Path,
    args: list[str],
    message: str,
) -> None:
    ckpt = tmp_path / "shared.pt"
    _write_checkpoint(ckpt, seed=5)
    resolved_args = [str(ckpt) if arg == "shared.pt" else arg for arg in args]

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "play_model_match.py"),
            *resolved_args,
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode != 0
    assert message in proc.stderr
    assert "Traceback" not in proc.stderr
