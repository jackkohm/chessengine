from types import SimpleNamespace

import torch

from neuralchessengine.pretrain.losses import pretrain_loss


def test_pretrain_loss_reports_masked_legal_and_attack_components() -> None:
    outputs = SimpleNamespace(
        masked_square_logits=torch.tensor(
            [
                [
                    [3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0] * 13,
                ]
            ],
            dtype=torch.float32,
        ),
        legal_move_logits=torch.tensor([[0.2, -0.1]], dtype=torch.float32),
        attack_map_logits=torch.tensor([[[0.3, -0.2], [0.1, 0.4]]], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        masked_square_targets=torch.tensor([[0, 2]], dtype=torch.long),
        masked_square_mask=torch.tensor([[True, False]]),
        legal_move_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        attack_map_targets=torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32),
    )

    _, metrics = pretrain_loss(outputs, batch)

    assert "masked_square_loss" in metrics
    assert "legal_move_loss" in metrics
    assert "attack_map_loss" in metrics
