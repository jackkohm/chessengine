from dataclasses import dataclass

import torch
from torch import nn

from neuralchessengine.model.embeddings import SquareTokenEmbedder
from neuralchessengine.model.transformer import TransformerTrunk


@dataclass(frozen=True)
class PlannerOutputs:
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


class OutputHeads(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.num_branches = config.num_branches
        self.branch_continuation_buckets = config.branch_continuation_buckets
        self.policy_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.rank_stability_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.improvement_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.branch_move_head = nn.Linear(config.d_model, config.num_branches * config.move_vocab_size)
        self.branch_reply_head = nn.Linear(config.d_model, config.num_branches * config.move_vocab_size)
        self.branch_hazard_head = nn.Linear(config.d_model, config.num_branches)
        self.branch_continuation_head = nn.Linear(
            config.d_model,
            config.num_branches * config.branch_continuation_buckets,
        )
        self.branch_wdl_head = nn.Linear(config.d_model, config.num_branches * 3)
        self.branch_diversity_head = nn.Linear(config.d_model, config.num_branches)
        self.branch_uncertainty_head = nn.Linear(config.d_model, config.num_branches)
        self.wdl_head = nn.Linear(config.d_model, 3)
        self.mate_distance_head = nn.Linear(config.d_model, config.mate_distance_bins)
        self.conversion_head = nn.Linear(config.d_model, config.conversion_bins)
        self.move_quality_head = nn.Linear(config.d_model, config.move_quality_bins)
        self.collapse_head = nn.Linear(config.d_model, config.collapse_bins)
        self.uncertainty_head = nn.Linear(config.d_model, 1)
        # Two scalars: halting (stability) and halting benefit / rank-regret supervision.
        self.halting_head = nn.Linear(config.d_model, 2)
        self.move_criticality_head = nn.Linear(config.d_model, 1)
        self.motif_head = nn.Linear(config.d_model, config.motif_dim)

    def forward(self, pooled, legal_move_mask) -> PlannerOutputs:
        if not legal_move_mask.any(dim=-1).all():
            raise ValueError(
                "Policy head requires at least one legal move in every batch row; "
                "terminal or zero-move positions must be filtered or handled before forward."
            )
        raw_policy = self.policy_head(pooled)
        masked_policy = raw_policy.masked_fill(~legal_move_mask, float("-inf"))
        raw_branch_moves = self.branch_move_head(pooled).view(pooled.shape[0], self.num_branches, legal_move_mask.shape[1])
        masked_branch_moves = raw_branch_moves.masked_fill(~legal_move_mask.unsqueeze(1), float("-inf"))
        raw_branch_reply = self.branch_reply_head(pooled).view(pooled.shape[0], self.num_branches, legal_move_mask.shape[1])
        branch_continuation = self.branch_continuation_head(pooled).view(
            pooled.shape[0],
            self.num_branches,
            self.branch_continuation_buckets,
        )
        branch_wdl = self.branch_wdl_head(pooled).view(pooled.shape[0], self.num_branches, 3)
        halt = self.halting_head(pooled)
        motif_logits = self.motif_head(pooled)
        return PlannerOutputs(
            policy_logits=masked_policy,
            rank_stability_logits=self.rank_stability_head(pooled),
            improvement_logits=self.improvement_head(pooled),
            branch_move_logits=masked_branch_moves,
            branch_reply_logits=raw_branch_reply,
            branch_hazard_logits=self.branch_hazard_head(pooled),
            branch_continuation_logits=branch_continuation,
            branch_wdl_logits=branch_wdl,
            branch_diversity=torch.sigmoid(self.branch_diversity_head(pooled)),
            branch_uncertainty=torch.nn.functional.softplus(self.branch_uncertainty_head(pooled)),
            wdl_logits=self.wdl_head(pooled),
            mate_distance_logits=self.mate_distance_head(pooled),
            conversion_logits=self.conversion_head(pooled),
            move_quality_logits=self.move_quality_head(pooled),
            collapse_logits=self.collapse_head(pooled),
            uncertainty=torch.nn.functional.softplus(self.uncertainty_head(pooled)).squeeze(-1),
            halting_logits=halt[:, 0],
            halting_benefit_logits=halt[:, 1],
            move_criticality_logits=self.move_criticality_head(pooled).squeeze(-1),
            motif_logits=motif_logits,
        )


class BaselinePlanner(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.embedder = SquareTokenEmbedder(config)
        self.trunk = TransformerTrunk(config)
        self.heads = OutputHeads(config)

    def forward(self, board) -> PlannerOutputs:
        tokens = self.embedder(board)
        encoded = self.trunk(tokens, padding_mask=board.padding_mask())
        pooled = encoded[:, 0]
        return self.heads(pooled, board.legal_move_mask)
