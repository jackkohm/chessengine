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
) -> ResearchMicroplanInferenceResult:
    """Run recurrent planning, optionally invoke :func:`run_micro_planner` once, then refine.

    This is additive to :func:`adaptive_recurrent_inference`: it uses the same
    ``embedder`` → ``step`` loop and does not change the recurrent planner
    architecture. Micro-plan feedback lives on this result object (and in
    ``microplan_result``); recurrent ``outputs`` are not silently overwritten
    by micro-plan tensors.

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

    Returns:
        :class:`ResearchMicroplanInferenceResult` with recurrent outputs, step counts,
        and optional micro-plan artifacts.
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
    )
