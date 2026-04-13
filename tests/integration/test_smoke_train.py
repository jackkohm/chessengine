import math
from types import SimpleNamespace

import torch

from neuralchessengine.eval.metrics import summarize_outputs


def test_smoke_training_runs_one_epoch_on_synthetic_data(monkeypatch) -> None:
    import neuralchessengine.training.supervised as supervised

    real_require_cuda = supervised.require_cuda
    calls = {"count": 0}

    def tracked_require_cuda():
        calls["count"] += 1
        return real_require_cuda()

    monkeypatch.setattr(supervised, "require_cuda", tracked_require_cuda)

    metrics = supervised.run_smoke_train(num_steps=2, batch_size=2)

    assert set(metrics) == {"loss", "policy_top1", "mean_uncertainty", "mean_halting"}
    assert metrics["loss"] > 0.0
    assert 0.0 <= metrics["policy_top1"] <= 1.0
    assert 0.0 <= metrics["mean_halting"] <= 1.0
    assert metrics["mean_uncertainty"] >= 0.0
    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["policy_top1"])
    assert math.isfinite(metrics["mean_uncertainty"])
    assert math.isfinite(metrics["mean_halting"])
    assert calls["count"] == 1


def test_summarize_outputs_returns_expected_summary_values() -> None:
    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[3.0, 1.0, float("-inf")], [0.5, 2.0, float("-inf")]], dtype=torch.float32),
        uncertainty=torch.tensor([0.2, 0.4], dtype=torch.float32),
        halting_logits=torch.tensor([0.0, 0.0], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        policy_targets=torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
    )

    summary = summarize_outputs(outputs, batch)

    assert set(summary) == {"policy_top1", "mean_uncertainty", "mean_halting"}
    assert math.isclose(summary["policy_top1"], 0.5, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(summary["mean_uncertainty"], 0.3, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(summary["mean_halting"], 0.5, rel_tol=1e-6, abs_tol=1e-6)
