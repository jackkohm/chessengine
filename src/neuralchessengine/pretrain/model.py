from dataclasses import dataclass

import torch
from torch import nn

from neuralchessengine.model.embeddings import SquareTokenEmbedder
from neuralchessengine.model.transformer import TransformerTrunk


@dataclass(frozen=True)
class PretrainOutputs:
    masked_square_logits: torch.Tensor
    legal_move_logits: torch.Tensor
    attack_map_logits: torch.Tensor
    material_summary_logits: torch.Tensor
    king_safety_logits: torch.Tensor
    drawability_logits: torch.Tensor
    repetition_logits: torch.Tensor
    next_move_logits: torch.Tensor
    next_in_check_logits: torch.Tensor
    next_irreversible_logits: torch.Tensor
    next_legal_count_bucket_logits: torch.Tensor


class RepresentationPretrainer(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.embedder = SquareTokenEmbedder(config)
        self.trunk = TransformerTrunk(config)
        self.masked_square_head = nn.Linear(config.d_model, 13)
        self.legal_move_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.attack_map_head = nn.Linear(config.d_model, 2)
        self.material_summary_head = nn.Linear(config.d_model, 10 * 9)
        self.king_safety_head = nn.Linear(config.d_model, 2 * 5)
        self.drawability_head = nn.Linear(config.d_model, 3)
        self.repetition_head = nn.Linear(config.d_model, 3)
        self.next_move_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.next_in_check_head = nn.Linear(config.d_model, 2)
        self.next_irreversible_head = nn.Linear(config.d_model, 2)
        self.next_legal_count_bucket_head = nn.Linear(config.d_model, 8)

    def forward(self, board) -> PretrainOutputs:
        tokens = self.embedder(board)
        encoded = self.trunk(tokens, padding_mask=board.padding_mask())
        square_tokens = encoded[:, 1:65]
        pooled = encoded[:, 0]
        return PretrainOutputs(
            masked_square_logits=self.masked_square_head(square_tokens),
            legal_move_logits=self.legal_move_head(pooled),
            attack_map_logits=self.attack_map_head(square_tokens),
            material_summary_logits=self.material_summary_head(pooled).view(pooled.shape[0], 10, 9),
            king_safety_logits=self.king_safety_head(pooled).view(pooled.shape[0], 2, 5),
            drawability_logits=self.drawability_head(pooled),
            repetition_logits=self.repetition_head(pooled),
            next_move_logits=self.next_move_head(pooled),
            next_in_check_logits=self.next_in_check_head(pooled),
            next_irreversible_logits=self.next_irreversible_head(pooled),
            next_legal_count_bucket_logits=self.next_legal_count_bucket_head(pooled),
        )
