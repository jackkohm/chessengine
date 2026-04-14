"""Training/smoke paths emit :func:`save_recurrent_planner_checkpoint`-compatible artifacts."""

from pathlib import Path

import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.runtime.planner_checkpoint import load_recurrent_planner_checkpoint

TRACE_FIXTURE = Path("tests/fixtures/search_traces/sample_trace.jsonl")


def _patch_cuda_to_cpu(module, monkeypatch) -> None:
    def cpu_cuda() -> torch.device:
        return torch.device("cpu")

    monkeypatch.setattr(module, "require_cuda", cpu_cuda)


def test_run_smoke_train_writes_loadable_planner_checkpoint(tmp_path: Path, monkeypatch) -> None:
    import neuralchessengine.training.supervised as supervised

    _patch_cuda_to_cpu(supervised, monkeypatch)
    ckpt = tmp_path / "smoke.pt"
    cfg = ModelConfig(num_recurrent_steps=3)
    metrics = supervised.run_smoke_train(
        num_steps=1,
        batch_size=1,
        model_config=cfg,
        planner_checkpoint_path=ckpt,
    )
    assert ckpt.is_file()
    assert "loss" in metrics
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert raw["model_config"]["num_recurrent_steps"] == cfg.num_recurrent_steps
    loaded = load_recurrent_planner_checkpoint(ckpt, device=torch.device("cpu"))
    assert loaded.num_recurrent_steps == cfg.num_recurrent_steps


def test_run_search_trace_supervised_smoke_writes_loadable_planner_checkpoint(
    tmp_path: Path, monkeypatch
) -> None:
    import neuralchessengine.training.search_trace_supervised as sts

    _patch_cuda_to_cpu(sts, monkeypatch)
    ckpt = tmp_path / "trace_sup.pt"
    cfg = ModelConfig(num_recurrent_steps=4)
    metrics = sts.run_search_trace_supervised_smoke(
        num_steps=1,
        planner_checkpoint_path=ckpt,
        model_config=cfg,
    )
    assert ckpt.is_file()
    assert "loss" in metrics
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert raw["model_config"]["num_recurrent_steps"] == cfg.num_recurrent_steps
    loaded = load_recurrent_planner_checkpoint(ckpt, device=torch.device("cpu"))
    assert loaded.num_recurrent_steps == cfg.num_recurrent_steps


def test_run_search_trace_supervised_smoke_defaults_checkpoint_depth_to_trace_snapshots(
    tmp_path: Path, monkeypatch
) -> None:
    import neuralchessengine.training.search_trace_supervised as sts

    _patch_cuda_to_cpu(sts, monkeypatch)
    ckpt = tmp_path / "trace_sup_default.pt"
    metrics = sts.run_search_trace_supervised_smoke(
        num_steps=1,
        planner_checkpoint_path=ckpt,
    )
    assert ckpt.is_file()
    assert "loss" in metrics
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    expected_steps = len(load_search_trace_records(sts.DEFAULT_SMOKE_TRACE_PATH)[0].snapshots)
    assert raw["model_config"]["num_recurrent_steps"] == expected_steps
    loaded = load_recurrent_planner_checkpoint(ckpt, device=torch.device("cpu"))
    assert loaded.num_recurrent_steps == expected_steps


def test_run_trace_distill_writes_loadable_planner_checkpoint(tmp_path: Path, monkeypatch) -> None:
    import neuralchessengine.training.distill_step as distill

    _patch_cuda_to_cpu(distill, monkeypatch)
    ckpt = tmp_path / "distill.pt"
    metrics = distill.run_trace_distill(num_steps=1, planner_checkpoint_path=ckpt)
    assert ckpt.is_file()
    assert "loss" in metrics
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    expected_steps = len(load_search_trace_records(TRACE_FIXTURE)[0].snapshots)
    assert raw["model_config"]["num_recurrent_steps"] == expected_steps
    loaded = load_recurrent_planner_checkpoint(ckpt, device=torch.device("cpu"))
    assert loaded.num_recurrent_steps == expected_steps

