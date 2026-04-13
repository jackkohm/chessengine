import torch
import torch.nn.functional as F

from neuralchessengine.training.losses import soft_cross_entropy


def recurrent_policy_loss(step_policy_logits: torch.Tensor, step_policy_targets: torch.Tensor) -> torch.Tensor:
    if step_policy_logits.shape[0] <= 1:
        return torch.zeros((), device=step_policy_logits.device, dtype=step_policy_logits.dtype)
    losses = [
        soft_cross_entropy(step_policy_logits[step_idx], step_policy_targets[step_idx])
        for step_idx in range(step_policy_logits.shape[0] - 1)
    ]
    return torch.stack(losses).mean()


def search_trace_total_loss(outputs, batch):
    policy = soft_cross_entropy(outputs.policy_logits, batch.policy_targets)
    step_policy = recurrent_policy_loss(outputs.step_policy_logits, batch.step_policy_targets)
    wdl = soft_cross_entropy(outputs.wdl_logits, batch.wdl_targets)
    move_quality = soft_cross_entropy(outputs.move_quality_logits, batch.move_quality_targets)
    collapse = soft_cross_entropy(outputs.collapse_logits, batch.collapse_targets)
    uncertainty = F.mse_loss(outputs.uncertainty, batch.uncertainty_targets)
    halting = F.binary_cross_entropy_with_logits(outputs.halting_logits, batch.halting_targets)
    loss = policy + step_policy + wdl + move_quality + collapse + uncertainty + halting
    return loss, {
        "loss": loss.detach(),
        "policy_loss": policy.detach(),
        "step_policy_loss": step_policy.detach(),
        "wdl_loss": wdl.detach(),
        "move_quality_loss": move_quality.detach(),
        "collapse_loss": collapse.detach(),
        "uncertainty_loss": uncertainty.detach(),
        "halting_loss": halting.detach(),
    }
