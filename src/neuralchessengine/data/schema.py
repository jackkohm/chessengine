from dataclasses import dataclass

import torch

from neuralchessengine.board.state import BoardBatch


@dataclass(frozen=True)
class TraceBatch:
    board: BoardBatch
    policy_targets: torch.Tensor
    top_n_policy_indices: torch.Tensor
    top_n_policy_mask: torch.Tensor
    wdl_targets: torch.Tensor
    mate_distance_targets: torch.Tensor
    conversion_targets: torch.Tensor
    move_quality_targets: torch.Tensor
    collapse_targets: torch.Tensor
    uncertainty_targets: torch.Tensor
    halting_targets: torch.Tensor
    motif_targets: torch.Tensor
    motif_mask: torch.Tensor

    def to(self, device: torch.device) -> "TraceBatch":
        return TraceBatch(
            board=self.board.to(device),
            policy_targets=self.policy_targets.to(device),
            top_n_policy_indices=self.top_n_policy_indices.to(device),
            top_n_policy_mask=self.top_n_policy_mask.to(device),
            wdl_targets=self.wdl_targets.to(device),
            mate_distance_targets=self.mate_distance_targets.to(device),
            conversion_targets=self.conversion_targets.to(device),
            move_quality_targets=self.move_quality_targets.to(device),
            collapse_targets=self.collapse_targets.to(device),
            uncertainty_targets=self.uncertainty_targets.to(device),
            halting_targets=self.halting_targets.to(device),
            motif_targets=self.motif_targets.to(device),
            motif_mask=self.motif_mask.to(device),
        )
