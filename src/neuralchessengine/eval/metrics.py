import torch


def summarize_outputs(outputs, batch):
    predicted = outputs.policy_logits.argmax(dim=-1)
    expected = batch.policy_targets.argmax(dim=-1)
    policy_top1 = (predicted == expected).to(torch.float32).mean()
    mean_uncertainty = outputs.uncertainty.mean()
    mean_halting = outputs.halting_logits.sigmoid().mean()
    return {
        "policy_top1": float(policy_top1.cpu()),
        "mean_uncertainty": float(mean_uncertainty.cpu()),
        "mean_halting": float(mean_halting.cpu()),
    }
