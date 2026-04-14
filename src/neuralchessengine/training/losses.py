import torch
import torch.nn.functional as F


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    safe_log_probs = log_probs.masked_fill(targets == 0, 0.0)
    return -(targets * safe_log_probs).sum(dim=-1).mean()


def total_loss(outputs, batch):
    policy = soft_cross_entropy(outputs.policy_logits, batch.policy_targets)
    wdl = soft_cross_entropy(outputs.wdl_logits, batch.wdl_targets)
    mate_distance = soft_cross_entropy(outputs.mate_distance_logits, batch.mate_distance_targets)
    conversion = soft_cross_entropy(outputs.conversion_logits, batch.conversion_targets)
    move_quality = soft_cross_entropy(outputs.move_quality_logits, batch.move_quality_targets)
    collapse = soft_cross_entropy(outputs.collapse_logits, batch.collapse_targets)
    uncertainty = F.mse_loss(outputs.uncertainty, batch.uncertainty_targets)
    halting = F.binary_cross_entropy_with_logits(outputs.halting_logits, batch.halting_targets)
    loss = policy + wdl + mate_distance + conversion + move_quality + collapse + uncertainty + halting
    return loss, {
        "loss": loss.detach(),
        "policy_loss": policy.detach(),
        "wdl_loss": wdl.detach(),
        "mate_distance_loss": mate_distance.detach(),
        "conversion_loss": conversion.detach(),
        "move_quality_loss": move_quality.detach(),
        "collapse_loss": collapse.detach(),
        "uncertainty_loss": uncertainty.detach(),
        "halting_loss": halting.detach(),
    }
