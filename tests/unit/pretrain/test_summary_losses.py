from types import SimpleNamespace

import torch

from neuralchessengine.pretrain.losses import pretrain_loss


def test_pretrain_loss_reports_summary_components() -> None:
    outputs = SimpleNamespace(
        masked_square_logits=torch.tensor([[[3.0] + [0.0] * 12]], dtype=torch.float32),
        legal_move_logits=torch.tensor([[0.2, -0.1]], dtype=torch.float32),
        attack_map_logits=torch.tensor([[[0.3, -0.2]]], dtype=torch.float32),
        material_summary_logits=torch.zeros(1, 10, 9, dtype=torch.float32),
        king_safety_logits=torch.zeros(1, 2, 5, dtype=torch.float32),
    )
    batch = SimpleNamespace(
        masked_square_targets=torch.tensor([[0]], dtype=torch.long),
        masked_square_mask=torch.tensor([[True]]),
        legal_move_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        attack_map_targets=torch.tensor([[[1.0, 0.0]]], dtype=torch.float32),
        material_summary_targets=torch.tensor([[8, 2, 2, 2, 1, 8, 2, 2, 2, 1]], dtype=torch.long),
        king_safety_targets=torch.tensor([[3, 0]], dtype=torch.long),
    )

    _, metrics = pretrain_loss(outputs, batch)

    assert "material_summary_loss" in metrics
    assert "king_safety_loss" in metrics
