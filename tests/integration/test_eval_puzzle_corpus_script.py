"""CLI smoke for puzzle corpus evaluation against a planner checkpoint."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.puzzle_corpus import load_puzzle_corpus
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.planner_checkpoint import save_recurrent_planner_checkpoint

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "puzzles" / "lichess_sample.csv"


def test_eval_puzzle_corpus_script_json_summary(tmp_path: Path) -> None:
    corpus = load_puzzle_corpus(FIXTURE)
    cfg = ModelConfig(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        num_recurrent_steps=2,
        dropout=0.0,
    )
    torch.manual_seed(7)
    planner = RecurrentPlanner(cfg)
    ckpt = tmp_path / "eval_planner.pt"
    save_recurrent_planner_checkpoint(planner, ckpt, model_config=cfg)

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval_puzzle_corpus.py"),
            "--checkpoint",
            str(ckpt),
            "--puzzle-csv",
            str(FIXTURE),
            "--device",
            "cpu",
            "--json",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())
    assert payload["num_puzzles"] == len(corpus.puzzles)
    assert payload["num_rejected"] == len(corpus.rejected)
    assert 0 <= payload["num_correct"] <= len(corpus.puzzles)
    assert "accuracy" in payload
    assert payload["metric"]
    assert payload["checkpoint"] == str(ckpt)
    assert payload["puzzle_csv"] == str(FIXTURE)
    assert payload["device"] == "cpu"
