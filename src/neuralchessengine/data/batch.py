import torch
import torch.nn.functional as F

from neuralchessengine.data.schema import TraceBatch
from neuralchessengine.data.trace_motifs import TACTICAL_MOTIF_DIM

TOP_N_POLICY_TARGET_COUNT = 3


def _default_top_n_policy_targets(policy_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    top_n_policy_indices = torch.zeros(
        (policy_indices.shape[0], TOP_N_POLICY_TARGET_COUNT),
        dtype=torch.long,
        device=policy_indices.device,
    )
    top_n_policy_mask = torch.zeros(
        (policy_indices.shape[0], TOP_N_POLICY_TARGET_COUNT),
        dtype=torch.bool,
        device=policy_indices.device,
    )
    top_n_policy_indices[:, 0] = policy_indices
    top_n_policy_mask[:, 0] = True
    return top_n_policy_indices, top_n_policy_mask


def _validate_top_n_policy_targets(
    policy_indices: torch.Tensor,
    top_n_policy_indices: torch.Tensor,
    top_n_policy_mask: torch.Tensor,
) -> None:
    expected_shape = (policy_indices.shape[0], TOP_N_POLICY_TARGET_COUNT)
    if tuple(top_n_policy_indices.shape) != expected_shape:
        raise ValueError(f"top_n_policy_indices must have shape {expected_shape}")
    if tuple(top_n_policy_mask.shape) != expected_shape:
        raise ValueError(f"top_n_policy_mask must have shape {expected_shape}")
    if top_n_policy_indices.dtype != torch.long:
        raise ValueError("top_n_policy_indices must use torch.long dtype")
    if top_n_policy_mask.dtype != torch.bool:
        raise ValueError("top_n_policy_mask must use torch.bool dtype")
    if not torch.all(top_n_policy_mask[:, 0]):
        raise ValueError("top_n_policy_mask must keep rank 0 active for every sample")
    if not torch.equal(top_n_policy_indices[:, 0], policy_indices):
        raise ValueError("top_n_policy_indices rank 0 must match policy_indices")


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
    top_n_policy_indices: torch.Tensor | None = None,
    top_n_policy_mask: torch.Tensor | None = None,
    motif_targets: torch.Tensor | None = None,
    motif_mask: torch.Tensor | None = None,
) -> TraceBatch:
    if (top_n_policy_indices is None) != (top_n_policy_mask is None):
        raise ValueError("top_n_policy_indices and top_n_policy_mask must be provided together")
    if top_n_policy_indices is None and top_n_policy_mask is None:
        top_n_policy_indices, top_n_policy_mask = _default_top_n_policy_targets(policy_indices)
    _validate_top_n_policy_targets(policy_indices, top_n_policy_indices, top_n_policy_mask)
    policy_targets = F.one_hot(policy_indices, num_classes=vocab_size).to(torch.float32)
    batch_size = policy_indices.shape[0]
    if motif_targets is None or motif_mask is None:
        if (motif_targets is None) != (motif_mask is None):
            raise ValueError("motif_targets and motif_mask must be provided together")
        motif_targets = torch.zeros((batch_size, TACTICAL_MOTIF_DIM), dtype=torch.float32, device=policy_indices.device)
        motif_mask = torch.zeros((batch_size,), dtype=torch.bool, device=policy_indices.device)
    return TraceBatch(
        board=board,
        policy_targets=policy_targets,
        top_n_policy_indices=top_n_policy_indices,
        top_n_policy_mask=top_n_policy_mask,
        wdl_targets=wdl_targets,
        mate_distance_targets=mate_distance_targets,
        conversion_targets=conversion_targets,
        move_quality_targets=move_quality_targets,
        collapse_targets=collapse_targets,
        uncertainty_targets=uncertainty_targets,
        halting_targets=halting_targets,
        motif_targets=motif_targets,
        motif_mask=motif_mask,
    )
