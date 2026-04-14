import math

from neuralchessengine.training.repetition_pretrain import run_repetition_pretrain_smoke


def test_repetition_pretrain_smoke_training_runs_on_cuda_fixture() -> None:
    metrics = run_repetition_pretrain_smoke(num_steps=2)

    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["repetition_loss"])
    assert metrics["repetition_loss"] > 0.0
