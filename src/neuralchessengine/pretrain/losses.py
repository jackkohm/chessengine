import torch
import torch.nn.functional as F


def pretrain_loss(outputs, batch):
    masked_logits = outputs.masked_square_logits[batch.masked_square_mask]
    masked_targets = batch.masked_square_targets[batch.masked_square_mask]
    masked_square = F.cross_entropy(masked_logits, masked_targets)
    legal_move = F.binary_cross_entropy_with_logits(outputs.legal_move_logits, batch.legal_move_targets)
    attack_map = F.binary_cross_entropy_with_logits(outputs.attack_map_logits, batch.attack_map_targets)
    loss = masked_square + legal_move + attack_map
    return loss, {
        "loss": loss.detach(),
        "masked_square_loss": masked_square.detach(),
        "legal_move_loss": legal_move.detach(),
        "attack_map_loss": attack_map.detach(),
    }
