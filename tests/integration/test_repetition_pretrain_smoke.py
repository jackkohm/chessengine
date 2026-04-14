import math

import pytest
import torch

from neuralchessengine.training.repetition_pretrain import run_repetition_pretrain_smoke


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this smoke path")
def test_repetition_pretrain_smoke_training_runs_on_cuda_fixture() -> None:
    metrics = run_repetition_pretrain_smoke(num_steps=2)

    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["repetition_loss"])
