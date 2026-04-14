import torch
import torch.nn.functional as F


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    safe_log_probs = log_probs.masked_fill(targets == 0, 0.0)
    return -(targets * safe_log_probs).sum(dim=-1).mean()


def top_n_pairwise_ranking_loss(
    policy_logits: torch.Tensor,
    top_n_policy_indices: torch.Tensor,
    top_n_policy_mask: torch.Tensor,
) -> torch.Tensor:
    if top_n_policy_indices.shape != top_n_policy_mask.shape:
        raise ValueError("top_n_policy_indices and top_n_policy_mask must have matching shapes")
    if policy_logits.shape[0] != top_n_policy_indices.shape[0]:
        raise ValueError("policy_logits and top_n_policy_indices must agree on batch size")
    if top_n_policy_indices.shape[-1] <= 1:
        return torch.zeros((), device=policy_logits.device, dtype=policy_logits.dtype)
    ranked_logits = policy_logits.gather(dim=1, index=top_n_policy_indices)
    pair_mask = top_n_policy_mask[:, :-1] & top_n_policy_mask[:, 1:]
    if not torch.any(pair_mask):
        return torch.zeros((), device=policy_logits.device, dtype=policy_logits.dtype)
    pairwise_differences = ranked_logits[:, :-1] - ranked_logits[:, 1:]
    return F.softplus(-pairwise_differences[pair_mask]).mean()


def total_loss(outputs, batch):
    policy = soft_cross_entropy(outputs.policy_logits, batch.policy_targets)
    top_n_ranking = top_n_pairwise_ranking_loss(
        outputs.policy_logits,
        batch.top_n_policy_indices,
        batch.top_n_policy_mask,
    )
    wdl = soft_cross_entropy(outputs.wdl_logits, batch.wdl_targets)
    mate_distance = soft_cross_entropy(outputs.mate_distance_logits, batch.mate_distance_targets)
    conversion = soft_cross_entropy(outputs.conversion_logits, batch.conversion_targets)
    move_quality = soft_cross_entropy(outputs.move_quality_logits, batch.move_quality_targets)
    collapse = soft_cross_entropy(outputs.collapse_logits, batch.collapse_targets)
    uncertainty = F.mse_loss(outputs.uncertainty, batch.uncertainty_targets)
    halting = F.binary_cross_entropy_with_logits(outputs.halting_logits, batch.halting_targets)
    loss = policy + top_n_ranking + wdl + mate_distance + conversion + move_quality + collapse + uncertainty + halting
    return loss, {
        "loss": loss.detach(),
        "policy_loss": policy.detach(),
        "top_n_ranking_loss": top_n_ranking.detach(),
        "wdl_loss": wdl.detach(),
        "mate_distance_loss": mate_distance.detach(),
        "conversion_loss": conversion.detach(),
        "move_quality_loss": move_quality.detach(),
        "collapse_loss": collapse.detach(),
        "uncertainty_loss": uncertainty.detach(),
        "halting_loss": halting.detach(),
    }
