from dataclasses import dataclass

import torch

from neuralchessengine.board.state import BoardBatch


@dataclass(frozen=True)
class PretrainBatch:
    board: BoardBatch
    original_square_tokens: torch.Tensor
    masked_square_targets: torch.Tensor
    masked_square_mask: torch.Tensor
    legal_move_targets: torch.Tensor
    attack_map_targets: torch.Tensor
    material_summary_targets: torch.Tensor
    king_safety_targets: torch.Tensor

    def to(self, device: torch.device) -> "PretrainBatch":
        return PretrainBatch(
            board=self.board.to(device),
            original_square_tokens=self.original_square_tokens.to(device),
            masked_square_targets=self.masked_square_targets.to(device),
            masked_square_mask=self.masked_square_mask.to(device),
            legal_move_targets=self.legal_move_targets.to(device),
            attack_map_targets=self.attack_map_targets.to(device),
            material_summary_targets=self.material_summary_targets.to(device),
            king_safety_targets=self.king_safety_targets.to(device),
        )
