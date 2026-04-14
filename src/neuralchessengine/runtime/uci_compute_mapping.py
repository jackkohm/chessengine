"""Map UCI ``go`` compute hints to bounded recurrent inference settings.

This module bridges :class:`~neuralchessengine.engine.uci.ComputeLimits` (parsed from
UCI) and the knobs exposed by :class:`~neuralchessengine.runtime.engine_move_selector.ModelMoveSelector`
/ :func:`~neuralchessengine.runtime.engine_move_selector.run_single_position_inference`.

Mapping (explicit heuristic, all values clamped)
------------------------------------------------
**Recurrent step budget** ``max_recurrent_steps`` (integer ``>= 1``, capped by
``max_recurrent_cap``):

1. **``depth``** — treated as a direct recurrent budget request:
   ``min(depth, max_recurrent_cap)`` when ``depth`` is set.

2. **``movetime``** — coarse time→steps conversion (not wall-clock enforcement):
   ``min(max(1, movetime_ms // MS_MOVETIME_PER_STEP), max_recurrent_cap)`` when
   ``movetime_ms > 0``, with ``MS_MOVETIME_PER_STEP = 50`` (~50 ms budget per
   extra recurrent step).

3. **Clocks** — if the side to move supplies its clock pair (``wtime``/``winc`` for
   White, ``btime``/``binc`` for Black), remaining thinking time is approximated as
   ``time + inc`` (missing inc treated as ``0``). That millisecond budget maps with
   ``min(max(1, remaining_ms // MS_CLOCK_PER_STEP), max_recurrent_cap)`` and
   ``MS_CLOCK_PER_STEP = 200``.

4. **``infinite``** — if **no** depth/movetime/clock candidate exists, use
   ``default_steps`` so infinite search stays bounded. When depth/movetime/clocks
   are present, ``infinite`` does not inflate the budget beyond those hints.

When multiple hints apply, the **maximum** of the derived candidates is taken
(so a larger GUI budget never reduces recurrent depth vs a smaller sibling hint),
then clamped to ``max_recurrent_cap``.

**Bare** ``go`` (no usable depth/movetime/clocks): ``max_recurrent_steps = default_steps``.

**Research micro-plan** — enabled when the chosen recurrent budget reaches
``RESEARCH_MICROPLAN_MIN_STEPS`` (12): ``use_research_microplan=True`` with
``post_microplan_refinement_steps=1`` so research mode stays bounded but exercises
the micro-plan path only on larger budgets.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess

from neuralchessengine.engine.uci import ComputeLimits

MS_MOVETIME_PER_STEP = 50
MS_CLOCK_PER_STEP = 200
RESEARCH_MICROPLAN_MIN_STEPS = 12


@dataclass(frozen=True, slots=True)
class ModelInferenceBudget:
    """Bounded inference knobs derived from UCI compute limits."""

    max_recurrent_steps: int
    use_research_microplan: bool
    post_microplan_refinement_steps: int


def _side_clock_budget_ms(board: chess.Board, limits: ComputeLimits) -> int | None:
    """Return approximate remaining ms for the side to move, or None if absent."""
    if board.turn == chess.WHITE:
        if limits.wtime_ms is None:
            return None
        inc = 0 if limits.winc_ms is None else limits.winc_ms
        return int(limits.wtime_ms) + max(inc, 0)
    if limits.btime_ms is None:
        return None
    inc = 0 if limits.binc_ms is None else limits.binc_ms
    return int(limits.btime_ms) + max(inc, 0)


def uci_compute_limits_to_model_inference(
    limits: ComputeLimits,
    *,
    board: chess.Board,
    default_steps: int,
    max_recurrent_cap: int,
) -> ModelInferenceBudget:
    """Translate ``limits`` into a :class:`ModelInferenceBudget` for model inference."""
    if default_steps < 1:
        raise ValueError("default_steps must be >= 1")
    if max_recurrent_cap < 1:
        raise ValueError("max_recurrent_cap must be >= 1")

    candidates: list[int] = []

    if limits.depth is not None:
        candidates.append(min(limits.depth, max_recurrent_cap))

    if limits.movetime_ms > 0:
        steps = max(1, limits.movetime_ms // MS_MOVETIME_PER_STEP)
        candidates.append(min(steps, max_recurrent_cap))

    rem = _side_clock_budget_ms(board, limits)
    if rem is not None:
        steps = max(1, rem // MS_CLOCK_PER_STEP)
        candidates.append(min(steps, max_recurrent_cap))

    if limits.infinite and not candidates:
        candidates.append(min(default_steps, max_recurrent_cap))

    if not candidates:
        max_steps = min(default_steps, max_recurrent_cap)
    else:
        max_steps = min(max(candidates), max_recurrent_cap)

    max_steps = max(1, max_steps)

    use_research = max_steps >= RESEARCH_MICROPLAN_MIN_STEPS
    post_micro = 1 if use_research else 0

    return ModelInferenceBudget(
        max_recurrent_steps=max_steps,
        use_research_microplan=use_research,
        post_microplan_refinement_steps=post_micro,
    )
