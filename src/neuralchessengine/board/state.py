from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BoardBatch:
    square_tokens: torch.Tensor
    global_features: torch.Tensor
    legal_move_mask: torch.Tensor

    def to(self, device: torch.device) -> "BoardBatch":
        return BoardBatch(
            square_tokens=self.square_tokens.to(device),
            global_features=self.global_features.to(device),
            legal_move_mask=self.legal_move_mask.to(device),
        )
