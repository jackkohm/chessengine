"""Step-by-step recurrent planning with halting-gated adaptive depth."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from neuralchessengine.model.heads import PlannerOutputs
from neuralchessengine.model.recurrent import RecurrentOutputs, RecurrentPlanner

if TYPE_CHECKING:
    from neuralchessengine.board.state import BoardBatch


@dataclass(frozen=True)
class AdaptiveInferenceResult:
    """Outcome of adaptive recurrent inference."""

    outputs: RecurrentOutputs
    steps_used: int
    halted_early: bool


def _recurrent_outputs_from_steps(step_outputs: list[PlannerOutputs]) -> RecurrentOutputs:
    last = step_outputs[-1]
    return RecurrentOutputs(
        policy_logits=last.policy_logits,
        rank_stability_logits=last.rank_stability_logits,
        improvement_logits=last.improvement_logits,
        branch_move_logits=last.branch_move_logits,
        branch_reply_logits=last.branch_reply_logits,
        branch_hazard_logits=last.branch_hazard_logits,
        branch_continuation_logits=last.branch_continuation_logits,
        branch_wdl_logits=last.branch_wdl_logits,
        branch_diversity=last.branch_diversity,
        branch_uncertainty=last.branch_uncertainty,
        wdl_logits=last.wdl_logits,
        mate_distance_logits=last.mate_distance_logits,
        conversion_logits=last.conversion_logits,
        move_quality_logits=last.move_quality_logits,
        collapse_logits=last.collapse_logits,
        uncertainty=last.uncertainty,
        halting_logits=last.halting_logits,
        halting_benefit_logits=last.halting_benefit_logits,
        move_criticality_logits=last.move_criticality_logits,
        motif_logits=last.motif_logits,
        step_policy_logits=torch.stack([output.policy_logits for output in step_outputs], dim=0),
        step_rank_stability_logits=torch.stack([output.rank_stability_logits for output in step_outputs], dim=0),
        step_improvement_logits=torch.stack([output.improvement_logits for output in step_outputs], dim=0),
        step_halting_logits=torch.stack([output.halting_logits for output in step_outputs], dim=0),
        step_halting_benefit_logits=torch.stack([output.halting_benefit_logits for output in step_outputs], dim=0),
        step_motif_logits=torch.stack([output.motif_logits for output in step_outputs], dim=0),
    )


def _default_halting_batch(outputs: PlannerOutputs, halting_prob_threshold: float) -> bool:
    probs = torch.sigmoid(outputs.halting_logits)
    return bool(torch.all(probs >= halting_prob_threshold).item())


def adaptive_recurrent_inference(
    planner: RecurrentPlanner,
    board: BoardBatch,
    *,
    min_steps: int,
    max_steps: int,
    halting_prob_threshold: float = 0.5,
    halting_check: Optional[Callable[[int, PlannerOutputs], bool]] = None,
) -> AdaptiveInferenceResult:
    """Run recurrent planning step-by-step with optional early exit on halting.

    This does not use :meth:`RecurrentPlanner.forward`; it applies the same
    ``embedder`` → repeated ``step`` loop so training and fixed-depth inference
    stay unchanged.

    Halting uses per-batch halting logits after each step. By default, inference
    stops once ``sigmoid(halting_logits) >= halting_prob_threshold`` for **all**
    batch rows (conservative batched behavior). Pass ``halting_check`` to
    override the stopping rule (e.g. for tests or custom gating).

    Args:
        planner: The recurrent planner (``num_recurrent_steps`` is ignored here).
        board: Input board batch.
        min_steps: Minimum planner steps before halting is considered.
        max_steps: Maximum planner steps (inclusive upper bound).
        halting_prob_threshold: Default halting threshold on sigmoid probabilities.
        halting_check: If set, called as ``halting_check(step_index, outputs)``
            with 1-based ``step_index`` after each step, only when
            ``step_index >= min_steps``. If it returns True, the loop stops.

    Returns:
        Final stacked :class:`RecurrentOutputs` for the executed steps, step count,
        and whether fewer than ``max_steps`` were used.
    """
    if min_steps < 1:
        raise ValueError("min_steps must be >= 1")
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if min_steps > max_steps:
        raise ValueError("min_steps must be <= max_steps")

    latent = planner.embedder(board)
    padding_mask = board.padding_mask()
    legal_move_mask = board.legal_move_mask
    step_outputs: list[PlannerOutputs] = []

    for step_index in range(1, max_steps + 1):
        latent, outputs = planner.step(latent, legal_move_mask, padding_mask)
        step_outputs.append(outputs)

        if step_index < min_steps:
            continue

        if halting_check is not None:
            if halting_check(step_index, outputs):
                break
        elif _default_halting_batch(outputs, halting_prob_threshold):
            break

    steps_used = len(step_outputs)
    halted_early = steps_used < max_steps
    return AdaptiveInferenceResult(
        outputs=_recurrent_outputs_from_steps(step_outputs),
        steps_used=steps_used,
        halted_early=halted_early,
    )
