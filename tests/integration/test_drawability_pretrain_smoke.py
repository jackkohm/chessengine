import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from neuralchessengine.training.drawability_pretrain import run_drawability_pretrain_smoke


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this smoke path")
def test_drawability_pretrain_smoke_training_runs_on_cuda_fixture() -> None:
    metrics = run_drawability_pretrain_smoke(num_steps=2)

    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["drawability_loss"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this smoke path")
def test_drawability_pretrain_smoke_script_runs_from_worktree() -> None:
    repo_root = Path(__file__).resolve().parents[2]

    result = subprocess.run(
        [sys.executable, "scripts/run_drawability_pretrain_smoke.py"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "drawability_loss" in result.stdout
