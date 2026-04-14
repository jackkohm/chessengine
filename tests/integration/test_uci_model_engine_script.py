"""Smoke the model-backed UCI script with a tiny on-disk checkpoint."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.planner_checkpoint import save_recurrent_planner_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def test_uci_model_engine_script_with_checkpoint(tmp_path: Path) -> None:
    cfg = ModelConfig(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        num_recurrent_steps=4,
        dropout=0.0,
    )
    torch.manual_seed(1)
    planner = RecurrentPlanner(cfg)
    ckpt = tmp_path / "planner.pt"
    save_recurrent_planner_checkpoint(planner, ckpt, model_config=cfg)

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "uci_model_engine.py"),
            "--checkpoint",
            str(ckpt),
            "--device",
            "cpu",
        ],
        input="uci\nisready\nposition startpos\ngo depth 2\nquit\n",
        text=True,
        capture_output=True,
        check=False,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "uciok" in out and "readyok" in out
    assert "bestmove " in out
