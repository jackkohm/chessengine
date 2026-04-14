"""Save/load :class:`~neuralchessengine.model.recurrent.RecurrentPlanner` for inference/runtime."""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Mapping

import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.model.recurrent import RecurrentPlanner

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
    allowed = {f.name for f in fields(ModelConfig)}
    unknown = set(raw.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown ModelConfig keys in checkpoint: {sorted(unknown)}")
    kwargs = {k: raw[k] for k in raw if k in allowed}
    try:
        return ModelConfig(**kwargs)
    except TypeError as exc:
        raise ValueError(f"Invalid ModelConfig fields in checkpoint: {exc}") from exc


def save_recurrent_planner_checkpoint(
    planner: RecurrentPlanner,
    path: str | Path,
    *,
    model_config: ModelConfig,
) -> None:
    """Persist ``planner`` weights plus ``model_config`` needed to reconstruct the same architecture.

    Args:
        planner: Planner to serialize.
        path: Destination path (``.pt`` / pickle torch format).
        model_config: Configuration used to construct ``planner``; must match architecture
            (including ``num_recurrent_steps``).
    """
    if planner.num_recurrent_steps != model_config.num_recurrent_steps:
        raise ValueError(
            "model_config.num_recurrent_steps must match planner.num_recurrent_steps "
            f"({model_config.num_recurrent_steps} != {planner.num_recurrent_steps})"
        )
    path = Path(path)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_config": asdict(model_config),
        "state_dict": planner.state_dict(),
    }
    _atomic_torch_save(payload, path)


def load_recurrent_planner_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str,
) -> RecurrentPlanner:
    """Load a planner written by :func:`save_recurrent_planner_checkpoint`.

    Args:
        path: Checkpoint file produced by this package.
        device: Target device (``\"cpu\"``, ``\"cuda\"``, ``\"cuda:0\"``, or :class:`torch.device`).

    Raises:
        FileNotFoundError: If ``path`` is missing.
        RuntimeError: If CUDA is requested but unavailable.
        ValueError: For missing/invalid metadata or obviously corrupt files.
        RuntimeError: If ``state_dict`` does not match the reconstructed architecture.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Planner checkpoint not found: {path}")

    dev = _parse_and_validate_device(device)

    try:
        payload = torch.load(path, map_location=dev, weights_only=False)
    except Exception as exc:
        raise ValueError(f"Malformed planner checkpoint (could not read {path}): {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(
            f"Malformed planner checkpoint: expected dict at top level, got {type(payload).__name__}"
        )

    version = payload.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "Unsupported planner checkpoint format_version "
            f"(got {version!r}, expected {CHECKPOINT_FORMAT_VERSION})"
        )

    if "model_config" not in payload or "state_dict" not in payload:
        raise ValueError("Malformed planner checkpoint: missing 'model_config' and/or 'state_dict'")

    config = _model_config_from_mapping(payload["model_config"])
    planner = RecurrentPlanner(config)
    try:
        planner.load_state_dict(payload["state_dict"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Incompatible planner checkpoint: state_dict does not match planner built from "
            "embedded model_config (size mismatch or unexpected keys)."
        ) from exc

    planner.to(dev)
    return planner
