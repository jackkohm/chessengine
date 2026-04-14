import math
from types import SimpleNamespace

import torch

from neuralchessengine.training.side_to_move_pretrain import side_to_move_pretrain_loss


def test_side_to_move_pretrain_loss_reports_components() -> None:
    outputs = SimpleNamespace(
        next_in_check_logits=torch.tensor([[0.1, 0.2]], dtype=torch.float32),
        next_irreversible_logits=torch.tensor([[0.3, 0.1]], dtype=torch.float32),
        next_legal_count_bucket_logits=torch.tensor(
            [[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]],
            dtype=torch.float32,
        ),
    )
    batch = SimpleNamespace(
        next_in_check_targets=torch.tensor([1], dtype=torch.long),
        next_irreversible_targets=torch.tensor([0], dtype=torch.long),
        next_legal_count_bucket_targets=torch.tensor([7], dtype=torch.long),
    )

    _, metrics = side_to_move_pretrain_loss(outputs, batch)

    assert "loss" in metrics
    assert "next_in_check_loss" in metrics
    assert "next_irreversible_loss" in metrics
    assert "next_legal_count_bucket_loss" in metrics
    assert math.isfinite(float(metrics["loss"]))
    assert math.isfinite(float(metrics["next_in_check_loss"]))
    assert math.isfinite(float(metrics["next_irreversible_loss"]))
    assert math.isfinite(float(metrics["next_legal_count_bucket_loss"]))
