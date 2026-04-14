import torch
import torch.nn.functional as F

from neuralchessengine.training.losses import soft_cross_entropy


def masked_binary_logits_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    legal_move_mask: torch.Tensor,
    supervision_mask: torch.Tensor,
) -> torch.Tensor:
    active_mask = legal_move_mask & supervision_mask
    legal_logits = logits[active_mask]
    legal_targets = targets[active_mask]
    if legal_logits.numel() == 0:
        raise ValueError("masked_binary_logits_loss requires at least one supervised legal move")
    return F.binary_cross_entropy_with_logits(legal_logits, legal_targets)


def masked_binary_logits_loss_steps(
    logits: torch.Tensor,
    targets: torch.Tensor,
    legal_move_mask: torch.Tensor,
    supervision_mask: torch.Tensor,
) -> torch.Tensor:
    """BCE over [S, B, V] logits where supervision_mask already encodes valid (step, batch) positions."""
    legal = legal_move_mask.unsqueeze(0).expand_as(logits)
    active_mask = legal & supervision_mask
    if not active_mask.any():
        return (logits * 0).sum()
    return F.binary_cross_entropy_with_logits(logits[active_mask], targets[active_mask])


def step_halting_logits_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    if not valid_mask.any():
        return (logits * 0).sum()
    return F.binary_cross_entropy_with_logits(logits[valid_mask], targets[valid_mask])


def motif_supervision_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Multi-label BCE for tactical motif slots; only batch rows with ``mask`` contribute."""
    if not mask.any():
        return (logits * 0).sum()
    return F.binary_cross_entropy_with_logits(logits[mask], targets[mask])


def halting_benefit_mse_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """MSE between sigmoid(logits) and bounded [0, 1] rank-regret / benefit targets."""
    return F.mse_loss(torch.sigmoid(logits), targets)


def step_halting_benefit_mse_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    if not valid_mask.any():
        return (logits * 0).sum()
    pred = torch.sigmoid(logits[valid_mask])
    return F.mse_loss(pred, targets[valid_mask])


def branch_move_loss(branch_move_logits: torch.Tensor, branch_move_targets: torch.Tensor) -> torch.Tensor:
    losses = [
        soft_cross_entropy(branch_move_logits[:, branch_idx, :], branch_move_targets[:, branch_idx, :])
        for branch_idx in range(branch_move_logits.shape[1])
    ]
    return torch.stack(losses).mean()


def branch_reply_loss(
    branch_reply_logits: torch.Tensor,
    branch_reply_targets: torch.Tensor,
    branch_reply_legal_masks: torch.Tensor,
) -> torch.Tensor:
    losses = []
    for branch_idx in range(branch_reply_logits.shape[1]):
        masked_logits = branch_reply_logits[:, branch_idx, :].masked_fill(
            ~branch_reply_legal_masks[:, branch_idx, :],
            float("-inf"),
        )
        losses.append(soft_cross_entropy(masked_logits, branch_reply_targets[:, branch_idx, :]))
    return torch.stack(losses).mean()


def branch_continuation_loss(
    branch_continuation_logits: torch.Tensor,
    branch_continuation_targets: torch.Tensor,
    expected_bucket_count: int | None = None,
) -> torch.Tensor:
    actual_bucket_count = branch_continuation_logits.shape[-1]
    if expected_bucket_count is not None and actual_bucket_count != expected_bucket_count:
        raise ValueError(
            "branch continuation bucket count mismatch: "
            f"batch labels expect {expected_bucket_count}, but model head emits {actual_bucket_count}"
        )
    if branch_continuation_targets.numel() > 0:
        min_target = int(branch_continuation_targets.min().item())
        max_target = int(branch_continuation_targets.max().item())
        if min_target < 0 or max_target >= actual_bucket_count:
            raise ValueError(
                "branch continuation targets must be within the model head bucket range: "
                f"got [{min_target}, {max_target}] for width {actual_bucket_count}"
            )
    return F.cross_entropy(
        branch_continuation_logits.reshape(-1, actual_bucket_count),
        branch_continuation_targets.reshape(-1),
    )


def recurrent_policy_loss(
    step_policy_logits: torch.Tensor,
    step_policy_targets: torch.Tensor,
    step_policy_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if step_policy_logits.shape[0] <= 1:
        return torch.zeros((), device=step_policy_logits.device, dtype=step_policy_logits.dtype)
    losses = []
    for step_idx in range(step_policy_logits.shape[0] - 1):
        logits = step_policy_logits[step_idx]
        targets = step_policy_targets[step_idx]
        if step_policy_mask is not None:
            valid = step_policy_mask[step_idx]
            if not valid.any():
                continue
            logits = logits[valid]
            targets = targets[valid]
        losses.append(soft_cross_entropy(logits, targets))
    if not losses:
        return torch.zeros((), device=step_policy_logits.device, dtype=step_policy_logits.dtype)
    return torch.stack(losses).mean()


def search_trace_total_loss(outputs, batch):
    policy = soft_cross_entropy(outputs.policy_logits, batch.policy_targets)
    step_policy = recurrent_policy_loss(
        outputs.step_policy_logits,
        batch.step_policy_targets,
        getattr(batch, "step_policy_mask", None),
    )
    rank_stability = masked_binary_logits_loss(
        outputs.rank_stability_logits,
        batch.rank_stability_targets,
        batch.board.legal_move_mask,
        batch.search_sensitivity_mask,
    )
    improvement = masked_binary_logits_loss(
        outputs.improvement_logits,
        batch.improvement_targets,
        batch.board.legal_move_mask,
        batch.search_sensitivity_mask,
    )
    num_step, batch_size, vocab = outputs.step_rank_stability_logits.shape
    device = outputs.step_rank_stability_logits.device
    step_ge_one = torch.arange(num_step, device=device).view(num_step, 1, 1).expand(num_step, batch_size, vocab) >= 1
    step_rank_stability = masked_binary_logits_loss_steps(
        outputs.step_rank_stability_logits,
        batch.step_rank_stability_targets,
        batch.board.legal_move_mask,
        batch.step_search_sensitivity_mask,
    )
    step_improvement = masked_binary_logits_loss_steps(
        outputs.step_improvement_logits,
        batch.step_improvement_targets,
        batch.board.legal_move_mask,
        batch.step_search_sensitivity_mask & step_ge_one,
    )
    step_halting = step_halting_logits_loss(
        outputs.step_halting_logits,
        batch.step_halting_targets,
        batch.step_halting_mask,
    )
    halting_benefit = halting_benefit_mse_loss(
        outputs.halting_benefit_logits,
        batch.halting_benefit_targets,
    )
    move_criticality = halting_benefit_mse_loss(
        outputs.move_criticality_logits,
        batch.move_criticality_targets,
    )
    step_halting_benefit = step_halting_benefit_mse_loss(
        outputs.step_halting_benefit_logits,
        batch.step_halting_benefit_targets,
        batch.step_halting_mask,
    )
    branch_moves = branch_move_loss(outputs.branch_move_logits, batch.branch_move_targets)
    branch_reply = branch_reply_loss(
        outputs.branch_reply_logits,
        batch.branch_reply_targets,
        batch.branch_reply_legal_masks,
    )
    branch_hazard = F.mse_loss(outputs.branch_hazard_logits, batch.branch_hazard_targets)
    branch_continuation = branch_continuation_loss(
        outputs.branch_continuation_logits,
        batch.branch_continuation_targets,
        expected_bucket_count=getattr(batch, "branch_continuation_bucket_count", None),
    )
    branch_wdl = torch.stack(
        [
            soft_cross_entropy(outputs.branch_wdl_logits[:, branch_idx, :], batch.branch_wdl_targets[:, branch_idx, :])
            for branch_idx in range(outputs.branch_wdl_logits.shape[1])
        ]
    ).mean()
    branch_diversity = F.mse_loss(outputs.branch_diversity, batch.branch_diversity_targets)
    branch_uncertainty = F.mse_loss(outputs.branch_uncertainty, batch.branch_uncertainty_targets)
    wdl = soft_cross_entropy(outputs.wdl_logits, batch.wdl_targets)
    mate_distance = soft_cross_entropy(outputs.mate_distance_logits, batch.mate_distance_targets)
    conversion = soft_cross_entropy(outputs.conversion_logits, batch.conversion_targets)
    move_quality = soft_cross_entropy(outputs.move_quality_logits, batch.move_quality_targets)
    collapse = soft_cross_entropy(outputs.collapse_logits, batch.collapse_targets)
    uncertainty = F.mse_loss(outputs.uncertainty, batch.uncertainty_targets)
    halting = F.binary_cross_entropy_with_logits(outputs.halting_logits, batch.halting_targets)
    motif = motif_supervision_loss(outputs.motif_logits, batch.motif_targets, batch.motif_mask)
    loss = (
        policy
        + step_policy
        + rank_stability
        + improvement
        + step_rank_stability
        + step_improvement
        + step_halting
        + halting_benefit
        + move_criticality
        + step_halting_benefit
        + branch_moves
        + branch_reply
        + branch_hazard
        + branch_continuation
        + branch_wdl
        + branch_diversity
        + branch_uncertainty
        + wdl
        + mate_distance
        + conversion
        + move_quality
        + collapse
        + uncertainty
        + halting
        + motif
    )
    return loss, {
        "loss": loss.detach(),
        "policy_loss": policy.detach(),
        "step_policy_loss": step_policy.detach(),
        "rank_stability_loss": rank_stability.detach(),
        "improvement_loss": improvement.detach(),
        "step_rank_stability_loss": step_rank_stability.detach(),
        "step_improvement_loss": step_improvement.detach(),
        "step_halting_loss": step_halting.detach(),
        "halting_benefit_loss": halting_benefit.detach(),
        "move_criticality_loss": move_criticality.detach(),
        "mean_move_criticality_target": batch.move_criticality_targets.mean().detach(),
        "step_halting_benefit_loss": step_halting_benefit.detach(),
        "mean_halting_benefit_target": batch.halting_benefit_targets.mean().detach(),
        "branch_move_loss": branch_moves.detach(),
        "branch_reply_loss": branch_reply.detach(),
        "branch_hazard_loss": branch_hazard.detach(),
        "branch_continuation_loss": branch_continuation.detach(),
        "branch_wdl_loss": branch_wdl.detach(),
        "branch_diversity_loss": branch_diversity.detach(),
        "branch_uncertainty_loss": branch_uncertainty.detach(),
        "wdl_loss": wdl.detach(),
        "mate_distance_loss": mate_distance.detach(),
        "conversion_loss": conversion.detach(),
        "move_quality_loss": move_quality.detach(),
        "collapse_loss": collapse.detach(),
        "uncertainty_loss": uncertainty.detach(),
        "halting_loss": halting.detach(),
        "motif_loss": motif.detach(),
    }
