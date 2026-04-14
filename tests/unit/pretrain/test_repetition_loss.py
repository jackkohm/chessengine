import math
from types import SimpleNamespace

import torch

from neuralchessengine.training.repetition_pretrain import repetition_pretrain_loss


def test_repetition_pretrain_loss_reports_repetition_component() -> None:
    outputs = SimpleNamespace(repetition_logits=torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32))
    batch = SimpleNamespace(repetition_targets=torch.tensor([2], dtype=torch.long))

    _, metrics = repetition_pretrain_loss(outputs, batch)

    assert "loss" in metrics
    assert "repetition_loss" in metrics
    assert math.isfinite(float(metrics["repetition_loss"]))
