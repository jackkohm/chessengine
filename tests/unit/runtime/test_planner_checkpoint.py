"""Checkpoint save/load for :class:`~neuralchessengine.model.recurrent.RecurrentPlanner`."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import chess
import pytest
import torch

import neuralchessengine.runtime.planner_checkpoint as planner_checkpoint_module
from neuralchessengine.config import ModelConfig
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.planner_checkpoint import (
    load_recurrent_planner_checkpoint,
    save_recurrent_planner_checkpoint,
)


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        num_recurrent_steps=3,
        dropout=0.0,
    )


def test_roundtrip_state_dict_matches_cpu(tmp_path: Path) -> None:
    cfg = _tiny_config()
    torch.manual_seed(42)
    planner0 = RecurrentPlanner(cfg)
    path = tmp_path / "ckpt.pt"
    save_recurrent_planner_checkpoint(planner0, path, model_config=cfg)

    planner1 = load_recurrent_planner_checkpoint(path, device=torch.device("cpu"))

    sd0 = planner0.state_dict()
    sd1 = planner1.state_dict()
    assert sd0.keys() == sd1.keys()
    for k in sd0:
        assert torch.equal(sd0[k].cpu(), sd1[k].cpu()), k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_roundtrip_load_to_cuda(tmp_path: Path) -> None:
    cfg = _tiny_config()
    torch.manual_seed(7)
    planner0 = RecurrentPlanner(cfg)
    path = tmp_path / "ckpt_cuda.pt"
    save_recurrent_planner_checkpoint(planner0, path, model_config=cfg)

    planner_cuda = load_recurrent_planner_checkpoint(path, device="cuda")
    assert next(planner_cuda.parameters()).device.type == "cuda"


def test_load_missing_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "nope.pt"
    with pytest.raises(FileNotFoundError, match="Planner checkpoint not found"):
        load_recurrent_planner_checkpoint(missing, device="cpu")


def test_load_cuda_requested_but_unavailable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = _tiny_config()
    planner = RecurrentPlanner(cfg)
    path = tmp_path / "ckpt.pt"
    save_recurrent_planner_checkpoint(planner, path, model_config=cfg)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Checkpoint load requested device.*cuda.*not available"):
        load_recurrent_planner_checkpoint(path, device="cuda")


def test_load_malformed_not_dict(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    torch.save([1, 2, 3], path)
    with pytest.raises(ValueError, match="Malformed planner checkpoint"):
        load_recurrent_planner_checkpoint(path, device="cpu")


def test_load_malformed_missing_fields(tmp_path: Path) -> None:
    path = tmp_path / "bad2.pt"
    torch.save({"format_version": 1}, path)
    with pytest.raises(ValueError, match="Malformed planner checkpoint"):
        load_recurrent_planner_checkpoint(path, device="cpu")


def test_load_unsupported_format_version(tmp_path: Path) -> None:
    cfg = _tiny_config()
    planner = RecurrentPlanner(cfg)
    path = tmp_path / "old.pt"
    torch.save(
        {
            "format_version": 999,
            "model_config": cfg.__dict__.copy(),
            "state_dict": planner.state_dict(),
        },
        path,
    )
    with pytest.raises(ValueError, match="Unsupported planner checkpoint format_version"):
        load_recurrent_planner_checkpoint(path, device="cpu")


def test_load_unknown_model_config_key(tmp_path: Path) -> None:
    cfg = _tiny_config()
    planner = RecurrentPlanner(cfg)
    d = cfg.__dict__.copy()
    d["bogus_field"] = 123
    path = tmp_path / "badcfg.pt"
    torch.save(
        {
            "format_version": 1,
            "model_config": d,
            "state_dict": planner.state_dict(),
        },
        path,
    )
    with pytest.raises(ValueError, match="Unknown ModelConfig keys"):
        load_recurrent_planner_checkpoint(path, device="cpu")


def test_load_incompatible_state_dict(tmp_path: Path) -> None:
    cfg_small = _tiny_config()
    cfg_large = ModelConfig(
        d_model=128,
        num_heads=8,
        ffn_dim=256,
        num_layers=2,
        num_recurrent_steps=3,
    )
    torch.manual_seed(0)
    planner_small = RecurrentPlanner(cfg_small)
    path = tmp_path / "mismatch.pt"
    torch.save(
        {
            "format_version": 1,
            "model_config": cfg_large.__dict__.copy(),
            "state_dict": planner_small.state_dict(),
        },
        path,
    )
    with pytest.raises(RuntimeError, match="Incompatible planner checkpoint"):
        load_recurrent_planner_checkpoint(path, device="cpu")


def test_save_recurrent_planner_checkpoint_is_atomic_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_config()
    planner = RecurrentPlanner(cfg)
    path = tmp_path / "planner.pt"
    original = b"known-good-planner"
    path.write_bytes(original)

    def failing_save(_payload, target_path):
        Path(target_path).write_bytes(b"corrupt-new-planner")
        raise RuntimeError("boom")

    monkeypatch.setattr(planner_checkpoint_module.torch, "save", failing_save)

    with pytest.raises(RuntimeError, match="boom"):
        save_recurrent_planner_checkpoint(planner, path, model_config=cfg)

    assert path.read_bytes() == original


def test_infer_single_move_script_with_checkpoint(tmp_path: Path) -> None:
    cfg = _tiny_config()
    torch.manual_seed(123)
    planner = RecurrentPlanner(cfg)
    ckpt = tmp_path / "planner.pt"
    save_recurrent_planner_checkpoint(planner, ckpt, model_config=cfg)

    repo_root = Path(__file__).resolve().parents[3]
    script = repo_root / "scripts" / "infer_single_move.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            chess.STARTING_FEN,
            "--checkpoint",
            str(ckpt),
            "--device",
            "cpu",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    uci = proc.stdout.strip()
    assert len(uci) == 4 or len(uci) == 5  # e2e4 or e7e8q


def test_infer_single_move_rejects_non_positive_steps(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    script = repo_root / "scripts" / "infer_single_move.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            chess.STARTING_FEN,
            "--steps",
            "0",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "--steps must be >= 1" in proc.stderr
