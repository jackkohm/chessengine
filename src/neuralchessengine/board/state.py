from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BoardBatch:
    square_tokens: torch.Tensor
    global_features: torch.Tensor
    legal_move_mask: torch.Tensor
    history_tokens: torch.Tensor
    history_mask: torch.Tensor
    history_irreversible: torch.Tensor

    def to(self, device: torch.device) -> "BoardBatch":
        return BoardBatch(
            square_tokens=self.square_tokens.to(device),
            global_features=self.global_features.to(device),
            legal_move_mask=self.legal_move_mask.to(device),
            history_tokens=self.history_tokens.to(device),
            history_mask=self.history_mask.to(device),
            history_irreversible=self.history_irreversible.to(device),
        )

    def padding_mask(self) -> torch.Tensor:
        base = torch.zeros(
            (self.square_tokens.shape[0], 1 + self.square_tokens.shape[1]),
            dtype=torch.bool,
            device=self.square_tokens.device,
        )
        return torch.cat([base, ~self.history_mask], dim=1)
