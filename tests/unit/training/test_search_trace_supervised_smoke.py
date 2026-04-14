import math
from pathlib import Path

import torch


def test_search_trace_supervised_smoke_loads_fixture_and_returns_summary(monkeypatch) -> None:
    import neuralchessengine.training.search_trace_supervised as supervised

    real_loader = supervised.load_search_trace_supervised_batch
    seen = {"path": None}
    calls = {"count": 0}

    def tracked_require_cuda() -> torch.device:
        calls["count"] += 1
        return torch.device("cpu")

    def tracked_loader(path: Path):
        seen["path"] = Path(path)
        return real_loader(path)

    monkeypatch.setattr(supervised, "require_cuda", tracked_require_cuda)
    monkeypatch.setattr(supervised, "load_search_trace_supervised_batch", tracked_loader)

    metrics = supervised.run_search_trace_supervised_smoke(num_steps=1)

    assert seen["path"] == Path("tests/fixtures/search_traces/sample_trace.jsonl")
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
    assert calls["count"] == 1
