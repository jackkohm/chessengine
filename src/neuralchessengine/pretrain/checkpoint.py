"""Save/load :class:`~neuralchessengine.pretrain.model.RepresentationPretrainer` and warm-start planners."""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Mapping

import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.pretrain.model import RepresentationPretrainer

CHECKPOINT_FORMAT_VERSION = 1


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    try:
        directory_fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _atomic_torch_save(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.tmp-",
        suffix=".pt",
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        torch.save(payload, temp_path)
        _fsync_file(temp_path)
        os.replace(temp_path, path)
        _fsync_directory(path.parent)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _parse_and_validate_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Checkpoint load requested device {dev!s}, but CUDA is not available "
            "(torch.cuda.is_available() is False)."
        )
    return dev


def _model_config_from_mapping(raw: object) -> ModelConfig:
    if not isinstance(raw, Mapping):
        raise ValueError(f"model_config must be a mapping, got {type(raw).__name__}")
    allowed = {field.name for field in fields(ModelConfig)}
    unknown = set(raw.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown ModelConfig keys in checkpoint: {sorted(unknown)}")
    kwargs = {key: raw[key] for key in raw if key in allowed}
    try:
        return ModelConfig(**kwargs)
    except TypeError as exc:
        raise ValueError(f"Invalid ModelConfig fields in checkpoint: {exc}") from exc


def _validate_pretrainer_matches_model_config(
    pretrainer: RepresentationPretrainer,
    model_config: ModelConfig,
) -> None:
    cpu_rng_state = torch.random.get_rng_state()
    try:
        candidate = RepresentationPretrainer(model_config)
        candidate.load_state_dict(pretrainer.state_dict(), strict=True)
    except RuntimeError as exc:
        raise ValueError(
            "RepresentationPretrainer state_dict does not match the supplied model_config."
        ) from exc
    finally:
        torch.random.set_rng_state(cpu_rng_state)


def save_representation_pretrainer_checkpoint(
    pretrainer: RepresentationPretrainer,
    path: str | Path,
    *,
    model_config: ModelConfig,
    training_state: Mapping[str, Any] | None = None,
) -> None:
    """Persist ``pretrainer`` weights plus the ``model_config`` needed to rebuild it."""
    _validate_pretrainer_matches_model_config(pretrainer, model_config)
    path = Path(path)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_config": asdict(model_config),
        "state_dict": pretrainer.state_dict(),
    }
    if training_state is not None:
        payload["training_state"] = dict(training_state)
    _atomic_torch_save(payload, path)


def load_representation_pretrainer_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str,
) -> RepresentationPretrainer:
    """Load a representation pretrainer checkpoint written by this package."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Representation pretrainer checkpoint not found: {path}")

    dev = _parse_and_validate_device(device)

    try:
        payload = torch.load(path, map_location=dev, weights_only=False)
    except Exception as exc:
        raise ValueError(
            f"Malformed representation pretrainer checkpoint (could not read {path}): {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise ValueError(
            "Malformed representation pretrainer checkpoint: expected dict at top level, "
            f"got {type(payload).__name__}"
        )

    version = payload.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "Unsupported representation pretrainer checkpoint format_version "
            f"(got {version!r}, expected {CHECKPOINT_FORMAT_VERSION})"
        )

    if "model_config" not in payload or "state_dict" not in payload:
        raise ValueError(
            "Malformed representation pretrainer checkpoint: missing 'model_config' and/or "
            "'state_dict'"
        )

    model_config = _model_config_from_mapping(payload["model_config"])
    pretrainer = RepresentationPretrainer(model_config)
    try:
        pretrainer.load_state_dict(payload["state_dict"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Incompatible representation pretrainer checkpoint: state_dict does not match "
            "model built from embedded model_config (size mismatch or unexpected keys)."
        ) from exc

    if "training_state" in payload:
        raw_training_state = payload["training_state"]
        if not isinstance(raw_training_state, Mapping):
            raise ValueError(
                "Malformed representation pretrainer checkpoint: training_state must be a mapping, "
                f"got {type(raw_training_state).__name__}"
            )
        setattr(pretrainer, "_checkpoint_training_state", dict(raw_training_state))
    pretrainer.to(dev)
    setattr(pretrainer, "_checkpoint_model_config", model_config)
    return pretrainer


def warm_start_recurrent_planner_from_pretrainer(
    pretrainer: RepresentationPretrainer,
    *,
    model_config: ModelConfig,
) -> RecurrentPlanner:
    """Build a runnable planner by copying only the clearly shared pretrainer weights.

    Transfer is intentionally conservative:
    - copy ``embedder`` -> planner ``embedder``
    - copy ``trunk`` -> planner recurrent ``step.trunk``
    - seed planner ``policy_head`` from ``next_move_head``

    All other planner heads remain at their native initialization.
    """
    _validate_pretrainer_matches_model_config(pretrainer, model_config)

    source_param = next(pretrainer.parameters(), None)
    source_device = source_param.device if source_param is not None else torch.device("cpu")
    planner = RecurrentPlanner(model_config).to(source_device)

    try:
        planner.embedder.load_state_dict(pretrainer.embedder.state_dict(), strict=True)
        planner.step.trunk.load_state_dict(pretrainer.trunk.state_dict(), strict=True)
    except RuntimeError as exc:
        raise ValueError(
            "Cannot warm-start planner: shared pretrainer backbone is incompatible with the "
            "supplied model_config."
        ) from exc

    policy_head = planner.step.heads.policy_head
    next_move_head = pretrainer.next_move_head
    if policy_head.weight.shape != next_move_head.weight.shape:
        raise ValueError(
            "Cannot warm-start planner: next_move_head weight shape does not match planner "
            "policy_head."
        )
    if policy_head.bias.shape != next_move_head.bias.shape:
        raise ValueError(
            "Cannot warm-start planner: next_move_head bias shape does not match planner "
            "policy_head."
        )

    with torch.no_grad():
        policy_head.weight.copy_(next_move_head.weight)
        policy_head.bias.copy_(next_move_head.bias)

    return planner
