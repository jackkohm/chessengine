import torch
import torch.nn.functional as F

from neuralchessengine.data.schema import TraceBatch


def collate_trace_batch(
    board,
    policy_indices: torch.Tensor,
    wdl_targets: torch.Tensor,
    mate_distance_targets: torch.Tensor,
    conversion_targets: torch.Tensor,
    move_quality_targets: torch.Tensor,
    collapse_targets: torch.Tensor,
    uncertainty_targets: torch.Tensor,
    halting_targets: torch.Tensor,
    vocab_size: int,
) -> TraceBatch:
    policy_targets = F.one_hot(policy_indices, num_classes=vocab_size).to(torch.float32)
    return TraceBatch(
        board=board,
        policy_targets=policy_targets,
        wdl_targets=wdl_targets,
        mate_distance_targets=mate_distance_targets,
        conversion_targets=conversion_targets,
        move_quality_targets=move_quality_targets,
        collapse_targets=collapse_targets,
        uncertainty_targets=uncertainty_targets,
        halting_targets=halting_targets,
    )
