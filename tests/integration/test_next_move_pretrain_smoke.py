import math

import pytest
import torch

from neuralchessengine.training.next_move_pretrain import run_next_move_pretrain_smoke


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this smoke path")
def test_next_move_pretrain_smoke_training_runs_on_cuda_fixture() -> None:
    metrics = run_next_move_pretrain_smoke(num_steps=2)

    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["next_move_loss"])
