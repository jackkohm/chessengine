import math


def test_smoke_training_runs_one_epoch_on_synthetic_data(monkeypatch) -> None:
    import neuralchessengine.training.supervised as supervised

    real_require_cuda = supervised.require_cuda
    calls = {"count": 0}

    def tracked_require_cuda():
        calls["count"] += 1
        return real_require_cuda()

    monkeypatch.setattr(supervised, "require_cuda", tracked_require_cuda)

    metrics = supervised.run_smoke_train(num_steps=2, batch_size=2)

    assert metrics["loss"] > 0.0
    assert 0.0 <= metrics["policy_top1"] <= 1.0
    assert 0.0 <= metrics["mean_halting"] <= 1.0
    assert metrics["mean_uncertainty"] >= 0.0
    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["policy_top1"])
    assert math.isfinite(metrics["mean_uncertainty"])
    assert math.isfinite(metrics["mean_halting"])
    assert calls["count"] == 1
