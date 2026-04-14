import math
from types import SimpleNamespace

import torch

from neuralchessengine.training.drawability_pretrain import drawability_pretrain_loss


def test_drawability_pretrain_loss_reports_component() -> None:
    outputs = SimpleNamespace(drawability_logits=torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32))
    batch = SimpleNamespace(drawability_targets=torch.tensor([2], dtype=torch.long))

    _, metrics = drawability_pretrain_loss(outputs, batch)

    assert "loss" in metrics
    assert "drawability_loss" in metrics
    assert math.isfinite(float(metrics["drawability_loss"]))
