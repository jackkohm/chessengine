import torch
import torch.nn.functional as F


def board_pretrain_loss_components(outputs, batch) -> dict[str, torch.Tensor]:
    masked_logits = outputs.masked_square_logits[batch.masked_square_mask]
    masked_targets = batch.masked_square_targets[batch.masked_square_mask]
    masked_square = F.cross_entropy(masked_logits, masked_targets)
    legal_move = F.binary_cross_entropy_with_logits(outputs.legal_move_logits, batch.legal_move_targets)
    attack_map = F.binary_cross_entropy_with_logits(outputs.attack_map_logits, batch.attack_map_targets)
    material_summary = F.cross_entropy(
        outputs.material_summary_logits.view(-1, outputs.material_summary_logits.shape[-1]),
        batch.material_summary_targets.view(-1),
    )
    king_safety = F.cross_entropy(
        outputs.king_safety_logits.view(-1, outputs.king_safety_logits.shape[-1]),
        batch.king_safety_targets.view(-1),
    )
    return {
        "masked_square": masked_square,
        "legal_move": legal_move,
        "attack_map": attack_map,
        "material_summary": material_summary,
        "king_safety": king_safety,
    }


def pretrain_loss(outputs, batch):
    components = board_pretrain_loss_components(outputs, batch)
    loss = sum(components.values())
    metrics = {
        "loss": loss.detach(),
        **{f"{name}_loss": value.detach() for name, value in components.items()},
    }
    return loss, metrics


def repetition_cross_entropy_loss(outputs, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(outputs.repetition_logits, targets)


def drawability_cross_entropy_loss(outputs, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(outputs.drawability_logits, targets)


def next_move_cross_entropy_loss(outputs, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(outputs.next_move_logits, targets)


def next_in_check_cross_entropy_loss(outputs, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(outputs.next_in_check_logits, targets)


def next_irreversible_cross_entropy_loss(outputs, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(outputs.next_irreversible_logits, targets)


def next_legal_count_bucket_cross_entropy_loss(outputs, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(outputs.next_legal_count_bucket_logits, targets)
