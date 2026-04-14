import math

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this smoke path")
def test_pretrain_smoke_training_runs_on_cuda_fixture() -> None:
    from neuralchessengine.training.pretrain import run_pretrain_smoke

    metrics = run_pretrain_smoke(num_steps=2, batch_size=2)

    for key in (
        "loss",
        "masked_square_loss",
        "legal_move_loss",
        "attack_map_loss",
        "material_summary_loss",
        "king_safety_loss",
    ):
        assert math.isfinite(metrics[key])
        assert metrics[key] > 0.0
