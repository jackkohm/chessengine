"""Representation pretrainer checkpointing and planner warm-start export."""

from pathlib import Path

import pytest
import torch

import neuralchessengine.pretrain.checkpoint as pretrain_checkpoint_module
from neuralchessengine.config import ModelConfig
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.pretrain.checkpoint import (
    load_representation_pretrainer_checkpoint,
    save_representation_pretrainer_checkpoint,
    warm_start_recurrent_planner_from_pretrainer,
)
from neuralchessengine.pretrain.model import RepresentationPretrainer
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


def test_representation_pretrainer_checkpoint_roundtrip_state_dict_matches_cpu(tmp_path: Path) -> None:
    cfg = _tiny_config()
    torch.manual_seed(42)
    pretrainer0 = RepresentationPretrainer(cfg)
    path = tmp_path / "pretrainer.pt"
    save_representation_pretrainer_checkpoint(pretrainer0, path, model_config=cfg)

    pretrainer1 = load_representation_pretrainer_checkpoint(path, device=torch.device("cpu"))

    sd0 = pretrainer0.state_dict()
    sd1 = pretrainer1.state_dict()
    assert sd0.keys() == sd1.keys()
    for key in sd0:
        assert torch.equal(sd0[key].cpu(), sd1[key].cpu()), key


def test_load_representation_pretrainer_checkpoint_rejects_unknown_model_config_keys(
    tmp_path: Path,
) -> None:
    cfg = _tiny_config()
    pretrainer = RepresentationPretrainer(cfg)
    payload = {
        "format_version": 1,
        "model_config": {**cfg.__dict__, "bogus_field": 123},
        "state_dict": pretrainer.state_dict(),
    }
    path = tmp_path / "badcfg.pt"
    torch.save(payload, path)

    with pytest.raises(ValueError, match="Unknown ModelConfig keys"):
        load_representation_pretrainer_checkpoint(path, device="cpu")


def test_representation_pretrainer_checkpoint_roundtrips_optional_training_state(
    tmp_path: Path,
) -> None:
    cfg = _tiny_config()
    pretrainer = RepresentationPretrainer(cfg)
    training_state = {
        "format_version": 1,
        "completed_rounds": 3,
        "recent_games": [
            {
                "history": {
                    "start_fen": "startpos",
                    "moves": ["e2e4", "e7e5"],
                },
                "result": "*",
                "termination": "max_plies",
                "ply_count": 2,
            }
        ],
        "optimizer_state_dict": {"state": {}, "param_groups": []},
    }
    path = tmp_path / "pretrainer_state.pt"

    save_representation_pretrainer_checkpoint(
        pretrainer,
        path,
        model_config=cfg,
        training_state=training_state,
    )

    loaded = load_representation_pretrainer_checkpoint(path, device="cpu")

    assert getattr(loaded, "_checkpoint_training_state") == training_state


def test_save_representation_pretrainer_checkpoint_is_atomic_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_config()
    pretrainer = RepresentationPretrainer(cfg)
    path = tmp_path / "pretrainer.pt"
    original = b"known-good"
    path.write_bytes(original)

    def failing_save(_payload, target_path):
        Path(target_path).write_bytes(b"corrupt-new-checkpoint")
        raise RuntimeError("boom")

    monkeypatch.setattr(pretrain_checkpoint_module.torch, "save", failing_save)

    with pytest.raises(RuntimeError, match="boom"):
        save_representation_pretrainer_checkpoint(pretrainer, path, model_config=cfg)

    assert path.read_bytes() == original


def test_warm_start_recurrent_planner_from_pretrainer_copies_shared_weights_and_policy_only() -> None:
    cfg = _tiny_config()
    pretrainer = RepresentationPretrainer(cfg)
    with torch.no_grad():
        for parameter in pretrainer.embedder.parameters():
            parameter.fill_(0.25)
        for parameter in pretrainer.trunk.parameters():
            parameter.fill_(0.5)
        pretrainer.next_move_head.weight.fill_(0.75)
        pretrainer.next_move_head.bias.fill_(1.25)

    torch.manual_seed(7)
    reference_planner = RecurrentPlanner(cfg)
    torch.manual_seed(7)
    planner = warm_start_recurrent_planner_from_pretrainer(pretrainer, model_config=cfg)

    for key, tensor in pretrainer.embedder.state_dict().items():
        assert torch.equal(tensor.cpu(), planner.embedder.state_dict()[key].cpu()), key
    for key, tensor in pretrainer.trunk.state_dict().items():
        assert torch.equal(tensor.cpu(), planner.step.trunk.state_dict()[key].cpu()), key
    assert torch.equal(planner.step.heads.policy_head.weight.cpu(), pretrainer.next_move_head.weight.cpu())
    assert torch.equal(planner.step.heads.policy_head.bias.cpu(), pretrainer.next_move_head.bias.cpu())
    assert torch.equal(
        planner.step.heads.rank_stability_head.weight.cpu(),
        reference_planner.step.heads.rank_stability_head.weight.cpu(),
    )
    assert torch.equal(
        planner.step.heads.rank_stability_head.bias.cpu(),
        reference_planner.step.heads.rank_stability_head.bias.cpu(),
    )


def test_warm_started_planner_exports_to_runtime_loadable_checkpoint(tmp_path: Path) -> None:
    cfg = _tiny_config()
    torch.manual_seed(11)
    pretrainer = RepresentationPretrainer(cfg)

    planner = warm_start_recurrent_planner_from_pretrainer(pretrainer, model_config=cfg)
    checkpoint_path = tmp_path / "planner.pt"
    save_recurrent_planner_checkpoint(planner, checkpoint_path, model_config=cfg)

    loaded = load_recurrent_planner_checkpoint(checkpoint_path, device="cpu")

    assert loaded.num_recurrent_steps == cfg.num_recurrent_steps
    assert torch.equal(
        loaded.step.heads.policy_head.weight.cpu(),
        pretrainer.next_move_head.weight.cpu(),
    )
