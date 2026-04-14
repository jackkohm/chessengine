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
        material_summary_logits=torch.zeros(1, 10, 9, dtype=torch.float32),
        king_safety_logits=torch.zeros(1, 2, 5, dtype=torch.float32),
    )
    batch = SimpleNamespace(
        masked_square_targets=torch.tensor([[0, 2]], dtype=torch.long),
        masked_square_mask=torch.tensor([[True, False]]),
        legal_move_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        attack_map_targets=torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32),
        material_summary_targets=torch.tensor([[8, 2, 2, 2, 1, 8, 2, 2, 2, 1]], dtype=torch.long),
        king_safety_targets=torch.tensor([[3, 0]], dtype=torch.long),
    )

    _, metrics = pretrain_loss(outputs, batch)

    assert "masked_square_loss" in metrics
    assert "legal_move_loss" in metrics
    assert "attack_map_loss" in metrics


def test_pretrain_loss_only_uses_masked_squares_for_reconstruction() -> None:
    outputs = SimpleNamespace(
        masked_square_logits=torch.tensor(
            [
                [
                    [3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [10.0, -10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ]
            ],
            dtype=torch.float32,
        ),
        legal_move_logits=torch.tensor([[0.2, -0.1]], dtype=torch.float32),
        attack_map_logits=torch.tensor([[[0.3, -0.2], [0.1, 0.4]]], dtype=torch.float32),
        material_summary_logits=torch.zeros(1, 10, 9, dtype=torch.float32),
        king_safety_logits=torch.zeros(1, 2, 5, dtype=torch.float32),
    )
    altered_outputs = SimpleNamespace(
        masked_square_logits=outputs.masked_square_logits.clone(),
        legal_move_logits=outputs.legal_move_logits,
        attack_map_logits=outputs.attack_map_logits,
        material_summary_logits=outputs.material_summary_logits,
        king_safety_logits=outputs.king_safety_logits,
    )
    altered_outputs.masked_square_logits[0, 1, :] = torch.tensor(
        [-10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
    )
    batch = SimpleNamespace(
        masked_square_targets=torch.tensor([[0, 2]], dtype=torch.long),
        masked_square_mask=torch.tensor([[True, False]]),
        legal_move_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        attack_map_targets=torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32),
        material_summary_targets=torch.tensor([[8, 2, 2, 2, 1, 8, 2, 2, 2, 1]], dtype=torch.long),
        king_safety_targets=torch.tensor([[3, 0]], dtype=torch.long),
    )

    _, metrics = pretrain_loss(outputs, batch)
    _, altered_metrics = pretrain_loss(altered_outputs, batch)

    assert torch.allclose(metrics["masked_square_loss"], altered_metrics["masked_square_loss"])
