"""Evaluate recurrent inference under multiple bounded compute regimes.

Builds on :func:`~neuralchessengine.runtime.adaptive_inference.adaptive_recurrent_inference`,
:func:`~neuralchessengine.runtime.research_microplan_inference.research_inference_with_microplan`,
and :class:`~neuralchessengine.data.search_trace_batch.SearchTraceBatch` supervision for
concrete compute–quality tradeoffs (Stage-7-style allocation inputs).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F

from neuralchessengine.model.heads import PlannerOutputs
from neuralchessengine.model.recurrent import RecurrentOutputs, RecurrentPlanner
from neuralchessengine.runtime.adaptive_inference import adaptive_recurrent_inference
from neuralchessengine.runtime.research_microplan_inference import research_inference_with_microplan
from neuralchessengine.training.losses import soft_cross_entropy
from neuralchessengine.training.search_trace import halting_benefit_mse_loss

if TYPE_CHECKING:
    from neuralchessengine.data.search_trace_batch import SearchTraceBatch


@dataclass
class ComputeRegimeSpec:
    """One recurrent (and optionally micro-plan) budget configuration."""

    name: str
    min_steps: int = 1
    max_steps: int = 4
    halting_prob_threshold: float = 0.5
    halting_check: Optional[Callable[[int, PlannerOutputs], bool]] = None
    microplan: bool = False
    max_recurrent_steps_before_micro: int | None = None
    min_steps_before_micro_trigger: int = 1
    min_steps_before_halting: int = 1
    post_microplan_refinement_steps: int = 0
    microplan_feedback_scale: float = 0.1
    micro_trigger: Optional[Callable[[int, PlannerOutputs], bool]] = None
    uncertainty_micro_trigger_threshold: float | None = None
    micro_num_branches: int | None = None


@dataclass(frozen=True)
class RegimeEvaluation:
    name: str
    metrics: dict[str, float]


@dataclass(frozen=True)
class ComputeAllocationReport:
    regimes: tuple[RegimeEvaluation, ...]


def summarize_regime_metrics(
    outputs: RecurrentOutputs,
    trace_batch: SearchTraceBatch,
    *,
    steps_used: int,
    halted_early: bool,
    microplan_invoked: bool = False,
    total_recurrent_steps: int | None = None,
    recurrent_steps_pre_micro: int | None = None,
    recurrent_steps_post_micro: int | None = None,
) -> dict[str, float]:
    """Aggregate supervision-aligned metrics for one regime run.

    Policy targets come from the search-trace batch; the final recurrent step is
    compared to ``step_policy_targets`` at
    ``min(steps_used - 1, num_trace_steps - 1)`` so partial runs align to the
    matching trace snapshot index.
    """
    if steps_used < 1:
        raise ValueError("steps_used must be >= 1")

    policy_ce = soft_cross_entropy(outputs.policy_logits, trace_batch.policy_targets).item()
    pred_move = outputs.policy_logits.argmax(dim=-1)
    targ_move = trace_batch.policy_targets.argmax(dim=-1)
    policy_top1 = float((pred_move == targ_move).float().mean().item())

    hb = halting_benefit_mse_loss(outputs.halting_benefit_logits, trace_batch.halting_benefit_targets).item()
    mean_halting_prob = float(torch.sigmoid(outputs.halting_logits).mean().item())
    halting_mae = float(
        (torch.sigmoid(outputs.halting_logits) - trace_batch.halting_targets).abs().mean().item()
    )

    num_trace_steps = trace_batch.step_policy_targets.shape[0]
    trace_si = min(steps_used - 1, num_trace_steps - 1)
    step_logits = outputs.step_policy_logits[-1]
    step_targets = trace_batch.step_policy_targets[trace_si]
    step_mask = trace_batch.step_policy_mask[trace_si]
    if step_mask.any():
        per_row = []
        for b in range(step_logits.shape[0]):
            if step_mask[b]:
                per_row.append(soft_cross_entropy(step_logits[b : b + 1], step_targets[b : b + 1]))
        final_step_ce = float(torch.stack(per_row).mean().item()) if per_row else float("nan")
    else:
        final_step_ce = float("nan")

    out: dict[str, float] = {
        "steps_used": float(steps_used),
        "halted_early": 1.0 if halted_early else 0.0,
        "microplan_invoked": 1.0 if microplan_invoked else 0.0,
        "policy_soft_ce": policy_ce,
        "policy_top1_acc": policy_top1,
        "halting_benefit_mse": hb,
        "mean_sigmoid_halting": mean_halting_prob,
        "halting_target_mae": halting_mae,
        "final_step_policy_soft_ce": final_step_ce,
    }

    if total_recurrent_steps is not None:
        out["total_recurrent_steps"] = float(total_recurrent_steps)
    if recurrent_steps_pre_micro is not None:
        out["recurrent_steps_pre_micro"] = float(recurrent_steps_pre_micro)
    if recurrent_steps_post_micro is not None:
        out["recurrent_steps_post_micro"] = float(recurrent_steps_post_micro)

    # Last executed step vs step halting-benefit supervision (masked).
    sb_logits = outputs.step_halting_benefit_logits[-1]
    sb_targets = trace_batch.step_halting_benefit_targets[trace_si]
    sb_mask = trace_batch.step_halting_mask[trace_si]
    if sb_mask.any():
        pred = torch.sigmoid(sb_logits[sb_mask])
        targ = sb_targets[sb_mask]
        out["step_halting_benefit_mse"] = float(F.mse_loss(pred, targ).item())
    else:
        out["step_halting_benefit_mse"] = float("nan")

    return out


def evaluate_compute_regimes(
    planner: RecurrentPlanner,
    trace_batch: SearchTraceBatch,
    regimes: Sequence[ComputeRegimeSpec],
    *,
    root_fens: list[str] | None = None,
) -> ComputeAllocationReport:
    """Run ``planner`` on ``trace_batch.board`` once per regime and collect metrics."""
    if not regimes:
        return ComputeAllocationReport(regimes=())

    need_fens = any(r.microplan for r in regimes)
    if need_fens:
        if root_fens is None:
            raise ValueError("root_fens is required when a regime uses microplan=True")
        if len(root_fens) != trace_batch.board.square_tokens.shape[0]:
            raise ValueError("root_fens length must match trace batch size")

    evaluations: list[RegimeEvaluation] = []

    for spec in regimes:
        if not spec.microplan:
            result = adaptive_recurrent_inference(
                planner,
                trace_batch.board,
                min_steps=spec.min_steps,
                max_steps=spec.max_steps,
                halting_prob_threshold=spec.halting_prob_threshold,
                halting_check=spec.halting_check,
            )
            metrics = summarize_regime_metrics(
                result.outputs,
                trace_batch,
                steps_used=result.steps_used,
                halted_early=result.halted_early,
            )
        else:
            cap = spec.max_recurrent_steps_before_micro if spec.max_recurrent_steps_before_micro is not None else spec.max_steps
            r = research_inference_with_microplan(
                planner,
                trace_batch.board,
                root_fens,
                min_steps_before_micro_trigger=spec.min_steps_before_micro_trigger,
                min_steps_before_halting=spec.min_steps_before_halting,
                max_recurrent_steps_before_micro=cap,
                halting_check=spec.halting_check,
                micro_trigger=spec.micro_trigger,
                uncertainty_micro_trigger_threshold=spec.uncertainty_micro_trigger_threshold,
                post_microplan_refinement_steps=spec.post_microplan_refinement_steps,
                micro_num_branches=spec.micro_num_branches,
                microplan_feedback_scale=spec.microplan_feedback_scale,
            )
            metrics = summarize_regime_metrics(
                r.outputs,
                trace_batch,
                steps_used=r.total_recurrent_steps,
                halted_early=r.halted_early_pre_micro,
                microplan_invoked=r.microplan_invoked,
                total_recurrent_steps=r.total_recurrent_steps,
                recurrent_steps_pre_micro=r.recurrent_steps_pre_micro,
                recurrent_steps_post_micro=r.recurrent_steps_post_micro,
            )

        evaluations.append(RegimeEvaluation(name=spec.name, metrics=metrics))

    return ComputeAllocationReport(regimes=tuple(evaluations))


def rank_regimes_by_efficiency(
    evaluations: Sequence[RegimeEvaluation],
    *,
    compute_penalty: float = 0.03,
) -> list[tuple[str, float, dict[str, float]]]:
    """Sort regimes by ``policy_top1_acc - compute_penalty * steps_used`` (higher better)."""
    scored: list[tuple[str, float, dict[str, float]]] = []
    for ev in evaluations:
        m = ev.metrics
        acc = m["policy_top1_acc"]
        steps = m.get("total_recurrent_steps", m["steps_used"])
        score = acc - compute_penalty * float(steps)
        scored.append((ev.name, score, m))
    scored.sort(key=lambda t: t[1], reverse=True)
    return scored


def select_regime_min_steps_subject_to_policy_floor(
    evaluations: Sequence[RegimeEvaluation],
    *,
    min_policy_top1: float,
) -> str | None:
    """Choose the lowest-``steps_used`` regime meeting ``policy_top1_acc >= min_policy_top1``."""
    feasible = [ev for ev in evaluations if ev.metrics["policy_top1_acc"] >= min_policy_top1]
    if not feasible:
        return None
    feasible.sort(key=lambda ev: ev.metrics["steps_used"])
    return feasible[0].name
