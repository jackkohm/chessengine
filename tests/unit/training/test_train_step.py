from types import SimpleNamespace

import pytest
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.training.losses import soft_cross_entropy, total_loss
from neuralchessengine.training.train_step import build_optimizer, train_step


def test_soft_cross_entropy_handles_masked_negative_infinity_logits() -> None:
    logits = torch.tensor([[0.0, float("-inf"), float("-inf")]], dtype=torch.float32)
    targets = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

    loss = soft_cross_entropy(logits, targets)

    assert torch.isfinite(loss)
    assert torch.allclose(loss, torch.tensor(0.0))


def test_total_loss_equals_sum_of_reported_components() -> None:
    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        wdl_logits=torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float32),
        mate_distance_logits=torch.tensor([[0.4, -0.1, 0.0, 0.2, -0.3, 0.1]], dtype=torch.float32),
        conversion_logits=torch.tensor([[0.2, 0.1, -0.4, 0.0]], dtype=torch.float32),
        move_quality_logits=torch.tensor([[0.1, 0.2]], dtype=torch.float32),
        collapse_logits=torch.tensor([[0.5, -0.4]], dtype=torch.float32),
        uncertainty=torch.tensor([0.25], dtype=torch.float32),
        halting_logits=torch.tensor([0.15], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        policy_targets=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        top_n_policy_indices=torch.tensor([[0, 1, 2]], dtype=torch.long),
        top_n_policy_mask=torch.tensor([[True, True, True]]),
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        mate_distance_targets=torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        conversion_targets=torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
    )

    loss, metrics = total_loss(outputs, batch)
    component_sum = (
        metrics["policy_loss"]
        + metrics["top_n_ranking_loss"]
        + metrics["wdl_loss"]
        + metrics["mate_distance_loss"]
        + metrics["conversion_loss"]
        + metrics["move_quality_loss"]
        + metrics["collapse_loss"]
        + metrics["uncertainty_loss"]
        + metrics["halting_loss"]
    )

    assert torch.allclose(loss.detach(), component_sum)
    assert torch.allclose(metrics["loss"], component_sum)
    assert metrics["top_n_ranking_loss"] > 0.0


def test_total_loss_masks_top_n_ranking_loss_without_successive_pairs() -> None:
    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        wdl_logits=torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float32),
        mate_distance_logits=torch.tensor([[0.4, -0.1, 0.0, 0.2, -0.3, 0.1]], dtype=torch.float32),
        conversion_logits=torch.tensor([[0.2, 0.1, -0.4, 0.0]], dtype=torch.float32),
        move_quality_logits=torch.tensor([[0.1, 0.2]], dtype=torch.float32),
        collapse_logits=torch.tensor([[0.5, -0.4]], dtype=torch.float32),
        uncertainty=torch.tensor([0.25], dtype=torch.float32),
        halting_logits=torch.tensor([0.15], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        policy_targets=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        top_n_policy_indices=torch.tensor([[0, 0, 0]], dtype=torch.long),
        top_n_policy_mask=torch.tensor([[True, False, False]]),
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        mate_distance_targets=torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        conversion_targets=torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
    )

    _, metrics = total_loss(outputs, batch)

    assert torch.allclose(metrics["top_n_ranking_loss"], torch.tensor(0.0))


def test_train_step_returns_finite_loss_and_updates_model() -> None:
    batch = build_synthetic_trace_batch(batch_size=2)
    model = RecurrentPlanner(ModelConfig())
    optimizer = build_optimizer(model, learning_rate=1e-3)
    before = next(model.parameters()).detach().clone()

    metrics = train_step(model, optimizer, batch, device=torch.device("cpu"))

    after = next(model.parameters()).detach()
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert not torch.equal(before, after)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this device contract check")
def test_train_step_requires_model_to_be_on_target_device() -> None:
    batch = build_synthetic_trace_batch(batch_size=2)
    model = RecurrentPlanner(ModelConfig())
    optimizer = build_optimizer(model, learning_rate=1e-3)

    with pytest.raises(ValueError, match="train_step expected model parameters on cuda"):
        train_step(model, optimizer, batch, device=torch.device("cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this execution path")
def test_train_step_runs_on_caller_managed_cuda_device() -> None:
    batch = build_synthetic_trace_batch(batch_size=2)
    device = torch.device("cuda")
    model = RecurrentPlanner(ModelConfig()).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    before = next(model.parameters()).detach().clone()

    metrics = train_step(model, optimizer, batch, device=device)

    after = next(model.parameters()).detach()
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert not torch.equal(before, after)
