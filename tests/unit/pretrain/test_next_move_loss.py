import math
from types import SimpleNamespace

import torch

from neuralchessengine.training.next_move_pretrain import next_move_pretrain_loss


def test_next_move_pretrain_loss_reports_component() -> None:
    outputs = SimpleNamespace(next_move_logits=torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32))
    batch = SimpleNamespace(next_move_targets=torch.tensor([2], dtype=torch.long))

    _, metrics = next_move_pretrain_loss(outputs, batch)

    assert "loss" in metrics
    assert "next_move_loss" in metrics
    assert math.isfinite(float(metrics["next_move_loss"]))
