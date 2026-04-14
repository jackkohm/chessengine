from dataclasses import dataclass

import torch
from torch import nn

from neuralchessengine.model.embeddings import SquareTokenEmbedder
from neuralchessengine.model.heads import OutputHeads
from neuralchessengine.model.transformer import TransformerTrunk


@dataclass(frozen=True)
class RecurrentOutputs:
    policy_logits: torch.Tensor
    rank_stability_logits: torch.Tensor
    improvement_logits: torch.Tensor
    branch_move_logits: torch.Tensor
    branch_reply_logits: torch.Tensor
    branch_hazard_logits: torch.Tensor
    branch_continuation_logits: torch.Tensor
    branch_wdl_logits: torch.Tensor
    branch_diversity: torch.Tensor
    branch_uncertainty: torch.Tensor
    wdl_logits: torch.Tensor
    mate_distance_logits: torch.Tensor
    conversion_logits: torch.Tensor
    move_quality_logits: torch.Tensor
    collapse_logits: torch.Tensor
    uncertainty: torch.Tensor
    halting_logits: torch.Tensor
    halting_benefit_logits: torch.Tensor
    move_criticality_logits: torch.Tensor
    motif_logits: torch.Tensor
    step_policy_logits: torch.Tensor
    step_rank_stability_logits: torch.Tensor
    step_improvement_logits: torch.Tensor
    step_halting_logits: torch.Tensor
    step_halting_benefit_logits: torch.Tensor
    step_motif_logits: torch.Tensor


class PlannerStep(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.trunk = TransformerTrunk(config)
        self.heads = OutputHeads(config)

    def forward(self, latent: torch.Tensor, legal_move_mask: torch.Tensor, padding_mask: torch.Tensor):
        encoded = self.trunk(latent, padding_mask=padding_mask)
        pooled = encoded[:, 0]
        outputs = self.heads(pooled, legal_move_mask)
        return latent + encoded, outputs


class RecurrentPlanner(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.num_recurrent_steps = config.num_recurrent_steps
        self.embedder = SquareTokenEmbedder(config)
        self.step = PlannerStep(config)

    def forward(self, board) -> RecurrentOutputs:
        latent = self.embedder(board)
        padding_mask = board.padding_mask()
        step_outputs = []
        for _ in range(self.num_recurrent_steps):
            latent, outputs = self.step(latent, board.legal_move_mask, padding_mask)
            step_outputs.append(outputs)

        last = step_outputs[-1]
        return RecurrentOutputs(
            policy_logits=last.policy_logits,
            rank_stability_logits=last.rank_stability_logits,
            improvement_logits=last.improvement_logits,
            branch_move_logits=last.branch_move_logits,
            branch_reply_logits=last.branch_reply_logits,
            branch_hazard_logits=last.branch_hazard_logits,
            branch_continuation_logits=last.branch_continuation_logits,
            branch_wdl_logits=last.branch_wdl_logits,
            branch_diversity=last.branch_diversity,
            branch_uncertainty=last.branch_uncertainty,
            wdl_logits=last.wdl_logits,
            mate_distance_logits=last.mate_distance_logits,
            conversion_logits=last.conversion_logits,
            move_quality_logits=last.move_quality_logits,
            collapse_logits=last.collapse_logits,
            uncertainty=last.uncertainty,
            halting_logits=last.halting_logits,
            halting_benefit_logits=last.halting_benefit_logits,
            move_criticality_logits=last.move_criticality_logits,
            motif_logits=last.motif_logits,
            step_policy_logits=torch.stack([output.policy_logits for output in step_outputs], dim=0),
            step_rank_stability_logits=torch.stack([output.rank_stability_logits for output in step_outputs], dim=0),
            step_improvement_logits=torch.stack([output.improvement_logits for output in step_outputs], dim=0),
            step_halting_logits=torch.stack([output.halting_logits for output in step_outputs], dim=0),
            step_halting_benefit_logits=torch.stack([output.halting_benefit_logits for output in step_outputs], dim=0),
            step_motif_logits=torch.stack([output.motif_logits for output in step_outputs], dim=0),
        )
