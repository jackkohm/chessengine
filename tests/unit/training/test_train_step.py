import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.training.losses import soft_cross_entropy
from neuralchessengine.training.train_step import build_optimizer, train_step


def test_soft_cross_entropy_handles_masked_negative_infinity_logits() -> None:
    logits = torch.tensor([[0.0, float("-inf"), float("-inf")]], dtype=torch.float32)
    targets = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

    loss = soft_cross_entropy(logits, targets)

    assert torch.isfinite(loss)
    assert torch.allclose(loss, torch.tensor(0.0))


def test_train_step_returns_finite_loss_and_updates_model() -> None:
    batch = build_synthetic_trace_batch(batch_size=2)
    model = RecurrentPlanner(ModelConfig())
    optimizer = build_optimizer(model, learning_rate=1e-3)
    before = next(model.parameters()).detach().clone()

    metrics = train_step(model, optimizer, batch, device=torch.device("cpu"))

    after = next(model.parameters()).detach()
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert not torch.equal(before, after)
