import math

import pytest
import torch

from neuralchessengine.training.search_trace_supervised import run_search_trace_supervised_smoke


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this smoke path")
def test_search_trace_supervised_smoke_training_runs_on_cuda_fixture() -> None:
    metrics = run_search_trace_supervised_smoke(num_steps=2)

    assert set(metrics) == {"loss", "top_n_ranking_loss", "policy_top1", "mean_uncertainty", "mean_halting"}
    assert metrics["loss"] > 0.0
    assert metrics["top_n_ranking_loss"] > 0.0
    assert 0.0 <= metrics["policy_top1"] <= 1.0
    assert 0.0 <= metrics["mean_halting"] <= 1.0
    assert metrics["mean_uncertainty"] >= 0.0
    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["top_n_ranking_loss"])
    assert math.isfinite(metrics["policy_top1"])
    assert math.isfinite(metrics["mean_uncertainty"])
    assert math.isfinite(metrics["mean_halting"])
