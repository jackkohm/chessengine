"""Bounded research inference: recurrent steps plus optional one-shot micro-planning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from neuralchessengine.model.heads import PlannerOutputs
from neuralchessengine.model.recurrent import RecurrentOutputs, RecurrentPlanner
from neuralchessengine.runtime.adaptive_inference import _recurrent_outputs_from_steps
from neuralchessengine.search.micro_planner import run_micro_planner

if TYPE_CHECKING:
    from neuralchessengine.board.state import BoardBatch


@dataclass(frozen=True)
class ResearchMicroplanInferenceResult:
    """Outcome of recurrent inference with optional micro-planning."""

    outputs: RecurrentOutputs
    recurrent_steps_pre_micro: int
    recurrent_steps_post_micro: int
    total_recurrent_steps: int
    microplan_invoked: bool
    microplan_result: object | None
    microplan_summary: dict | None
    halted_early_pre_micro: bool
    microplan_feedback_metadata: dict | None


def _should_run_microplan(
    step_index: int,
    outputs: PlannerOutputs,
    micro_trigger: Optional[Callable[[int, PlannerOutputs], bool]],
    uncertainty_micro_trigger_threshold: float | None,
) -> bool:
    if micro_trigger is not None:
        return bool(micro_trigger(step_index, outputs))
    if uncertainty_micro_trigger_threshold is not None:
        return bool(torch.any(outputs.uncertainty >= uncertainty_micro_trigger_threshold).item())
    return False


def _microplan_summary(result: object) -> dict:
    selected_moves = getattr(result, "selected_moves")
    child_uncertainty = getattr(result, "child_uncertainty")
    nroots = len(selected_moves)
    nbranch = len(selected_moves[0]) if selected_moves else 0
    return {
        "num_root_positions": nroots,
        "num_branches_per_root": nbranch,
        "mean_child_uncertainty": float(child_uncertainty.mean().item()),
    }


def _deterministic_unit_direction(d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Fixed unit vector in R^{d_model} for bounded latent write-back (no learned weights)."""
    idx = torch.arange(d_model, device=device, dtype=dtype)
    v = torch.sin(idx * (2.404825557695077 / max(d_model, 1)))
    return v / (v.norm() + 1e-8)


def _apply_microplan_latent_feedback(
    latent: torch.Tensor,
    microplan_result: object,
    *,
    scale: float,
) -> tuple[torch.Tensor, dict]:
    """Inject a deterministic summary of micro-plan child uncertainty into the global token.

    This does not change the transformer trunk; it only adjusts the recurrent latent
    state before post-micro :meth:`RecurrentPlanner.step` calls. Scalars are bounded via
    ``tanh(mean child uncertainty per root)`` and scaled by ``scale``.
    """
    child_uncertainty = getattr(microplan_result, "child_uncertainty", None)
    if not isinstance(child_uncertainty, torch.Tensor):
        raise TypeError("microplan_result.child_uncertainty must be a torch.Tensor")
    u = child_uncertainty.to(device=latent.device, dtype=latent.dtype)
    if u.dim() != 2:
        raise ValueError("child_uncertainty must be 2-D [batch, branches]")
    per_root_mean = u.mean(dim=1)
    bounded = torch.tanh(per_root_mean)
    d_model = latent.shape[-1]
    direction = _deterministic_unit_direction(d_model, latent.device, latent.dtype)
    delta = (float(scale) * bounded).unsqueeze(-1) * direction
    latent_out = latent.clone()
    latent_out[:, 0] = latent_out[:, 0] + delta
    applied = float(scale) != 0.0 and bool(torch.any(delta != 0).item())
    meta = {
        "applied": applied,
        "scale": float(scale),
        "per_batch_feedback_scalar": [float(x) for x in bounded.detach().cpu().tolist()],
        "mean_child_uncertainty_per_root": [float(x) for x in per_root_mean.detach().cpu().tolist()],
        "global_token_index": 0,
        "direction_l2_norm": float(direction.norm().item()),
    }
    return latent_out, meta


def research_inference_with_microplan(
    planner: RecurrentPlanner,
    board: BoardBatch,
    root_fens: list[str],
    *,
    min_steps_before_micro_trigger: int = 1,
    min_steps_before_halting: int = 1,
    max_recurrent_steps_before_micro: int,
    halting_check: Optional[Callable[[int, PlannerOutputs], bool]] = None,
    micro_trigger: Optional[Callable[[int, PlannerOutputs], bool]] = None,
    uncertainty_micro_trigger_threshold: float | None = None,
    post_microplan_refinement_steps: int = 0,
    micro_num_branches: int | None = None,
    microplan_feedback_scale: float = 0.1,
) -> ResearchMicroplanInferenceResult:
    """Run recurrent planning, optionally invoke :func:`run_micro_planner` once, then refine.

    This is additive to :func:`adaptive_recurrent_inference`: it uses the same
    ``embedder`` → ``step`` loop and does not change the recurrent planner
    architecture. When micro-planning runs and ``post_microplan_refinement_steps > 0``,
    a bounded summary of micro-plan child uncertainty is written into the global
    latent token **before** those refinement steps (see ``microplan_feedback_metadata``).

    Phase 1 runs at most ``max_recurrent_steps_before_micro`` planner steps.
    After ``min_steps_before_micro_trigger``, each step may invoke micro-planning
    when ``micro_trigger`` returns True, or when any batch uncertainty reaches
    ``uncertainty_micro_trigger_threshold`` (if ``micro_trigger`` is omitted).
    If ``halting_check`` is set, it is evaluated after ``min_steps_before_halting``
    and stops phase 1 without micro-planning when it returns True (checked before
    micro triggers on the same step).

    When micro-planning runs, phase 2 appends up to ``post_microplan_refinement_steps``
    additional ``planner.step`` calls continuing from the current latent state.

    Args:
        planner: Recurrent planner (same module used for micro-planning forwards).
        board: Input batch (must align with ``root_fens`` row-wise).
        root_fens: Root FEN string per batch row; required for micro-planning.
        min_steps_before_micro_trigger: 1-based step index before micro rules apply.
        min_steps_before_halting: 1-based step index before ``halting_check`` applies.
        max_recurrent_steps_before_micro: Upper bound on phase-1 recurrent steps.
        halting_check: Optional early exit for phase 1 (no micro-planning).
        micro_trigger: Optional ``(step_index, outputs) -> bool``; if provided,
            overrides uncertainty-based triggering unless you rely solely on threshold
            by passing ``micro_trigger=None`` and setting the threshold.
        uncertainty_micro_trigger_threshold: Trigger micro when any uncertainty
            is >= this value (only if ``micro_trigger`` is None).
        post_microplan_refinement_steps: Extra recurrent steps after micro-planning.
        micro_num_branches: Forwarded to :func:`run_micro_planner` when invoked.
        microplan_feedback_scale: Scale for deterministic latent write-back from micro-plan
            evidence before post-micro refinement. ``0.0`` disables the adjustment (metadata
            still records ``applied: False`` when refinement runs).

    Returns:
        :class:`ResearchMicroplanInferenceResult` with recurrent outputs, step counts,
        optional micro-plan artifacts, and optional ``microplan_feedback_metadata``.
    """
    if len(root_fens) != board.square_tokens.shape[0]:
        raise ValueError("root_fens length must match board batch size")
    if min_steps_before_micro_trigger < 1:
        raise ValueError("min_steps_before_micro_trigger must be >= 1")
    if min_steps_before_halting < 1:
        raise ValueError("min_steps_before_halting must be >= 1")
    if max_recurrent_steps_before_micro < 1:
        raise ValueError("max_recurrent_steps_before_micro must be >= 1")
    if post_microplan_refinement_steps < 0:
        raise ValueError("post_microplan_refinement_steps must be >= 0")

    latent = planner.embedder(board)
    padding_mask = board.padding_mask()
    legal_move_mask = board.legal_move_mask
    step_outputs: list[PlannerOutputs] = []

    microplan_invoked = False
    microplan_result: object | None = None
    microplan_feedback_metadata: dict | None = None

    for step_index in range(1, max_recurrent_steps_before_micro + 1):
        latent, outputs = planner.step(latent, legal_move_mask, padding_mask)
        step_outputs.append(outputs)

        if step_index >= min_steps_before_halting and halting_check is not None:
            if halting_check(step_index, outputs):
                break

        if step_index >= min_steps_before_micro_trigger and _should_run_microplan(
            step_index,
            outputs,
            micro_trigger,
            uncertainty_micro_trigger_threshold,
        ):
            microplan_result = run_micro_planner(planner, root_fens, num_branches=micro_num_branches)
            microplan_invoked = True
            break

    recurrent_steps_pre_micro = len(step_outputs)

    if microplan_invoked and microplan_result is not None and post_microplan_refinement_steps > 0:
        latent, microplan_feedback_metadata = _apply_microplan_latent_feedback(
            latent,
            microplan_result,
            scale=microplan_feedback_scale,
        )
        microplan_feedback_metadata = {
            **microplan_feedback_metadata,
            "refinement_steps_after_writeback": post_microplan_refinement_steps,
        }

    if microplan_invoked:
        for _ in range(post_microplan_refinement_steps):
            latent, outputs = planner.step(latent, legal_move_mask, padding_mask)
            step_outputs.append(outputs)

    recurrent_steps_post_micro = len(step_outputs) - recurrent_steps_pre_micro if microplan_invoked else 0
    total_recurrent_steps = len(step_outputs)

    halted_early_pre_micro = (
        recurrent_steps_pre_micro < max_recurrent_steps_before_micro and not microplan_invoked
    )

    microplan_summary = _microplan_summary(microplan_result) if microplan_result is not None else None

    return ResearchMicroplanInferenceResult(
        outputs=_recurrent_outputs_from_steps(step_outputs),
        recurrent_steps_pre_micro=recurrent_steps_pre_micro,
        recurrent_steps_post_micro=recurrent_steps_post_micro,
        total_recurrent_steps=total_recurrent_steps,
        microplan_invoked=microplan_invoked,
        microplan_result=microplan_result,
        microplan_summary=microplan_summary,
        halted_early_pre_micro=halted_early_pre_micro,
        microplan_feedback_metadata=microplan_feedback_metadata,
    )
