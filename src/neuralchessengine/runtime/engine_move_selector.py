"""Single-position model inference and move selection.

Move choice rule (default path)
--------------------------------
**Legal masked policy argmax**: after recurrent inference, take the final
``policy_logits`` row for the position, intersect with the board's legal-move
bitmask (same mask used for training / the policy head), and return the UCI move
for the index of maximum logit. Illegal slots are treated as :math:`-\\infty`
before the argmax, so the selected index always corresponds to a legal move when
at least one legal move exists.

Optional bounded research refinement
------------------------------------
When ``use_research_microplan`` is enabled, inference uses
:func:`~neuralchessengine.runtime.research_microplan_inference.research_inference_with_microplan`
with a **single** micro-planning invocation at the end of the recurrent budget
(``micro_trigger`` true only when the recurrent step index reaches the configured
maximum) and at most ``post_microplan_refinement_steps`` additional recurrent
steps afterward. At least one refinement step is enforced in research mode so the
returned policy logits reflect the micro-plan. This keeps extra compute bounded
and explicit.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import chess
import torch

from neuralchessengine.board.encoding import encode_history_positions
from neuralchessengine.engine.uci import ComputeLimits
from neuralchessengine.board.history import historical_position_from_board
from neuralchessengine.board.move_vocab import index_to_move
from neuralchessengine.runtime.adaptive_inference import AdaptiveInferenceResult, adaptive_recurrent_inference
from neuralchessengine.runtime.research_microplan_inference import (
    ResearchMicroplanInferenceResult,
    research_inference_with_microplan,
)
from neuralchessengine.runtime.uci_compute_mapping import uci_compute_limits_to_model_inference

if TYPE_CHECKING:
    from neuralchessengine.board.state import BoardBatch
    from neuralchessengine.model.recurrent import RecurrentPlanner


def uci_from_masked_policy_argmax(
    policy_logits_1d: torch.Tensor,
    legal_move_mask_1d: torch.Tensor,
) -> str:
    """Return UCI for argmax over logits masked to legal moves only.

    Args:
        policy_logits_1d: Shape ``[move_vocab_size]``.
        legal_move_mask_1d: Boolean shape ``[move_vocab_size]``, True for legal moves.

    Raises:
        ValueError: If no legal move slot is set in the mask.
    """
    if legal_move_mask_1d.dtype != torch.bool:
        legal_move_mask_1d = legal_move_mask_1d.bool()
    if not bool(legal_move_mask_1d.any().item()):
        raise ValueError("legal_move_mask has no legal move; cannot select a move")
    masked = policy_logits_1d.masked_fill(~legal_move_mask_1d, float("-inf"))
    idx = int(masked.argmax().item())
    return index_to_move(idx)


def run_single_position_inference(
    planner: RecurrentPlanner,
    board_batch: BoardBatch,
    *,
    max_recurrent_steps: int,
    use_research_microplan: bool = False,
    root_fens: list[str] | None = None,
    post_microplan_refinement_steps: int = 0,
    halting_prob_threshold: float = 0.5,
    halting_check: Optional[Callable[[int, object], bool]] = None,
) -> AdaptiveInferenceResult | ResearchMicroplanInferenceResult:
    """Run bounded recurrent inference for a batch (typically batch size 1).

    Default path uses :func:`~neuralchessengine.runtime.adaptive_inference.adaptive_recurrent_inference`
    with ``min_steps=1`` and halting that stops after exactly ``max_recurrent_steps``
    planner steps (no early exit from default halting probabilities).

    When ``use_research_microplan`` is True, runs research inference with one-shot
    micro-planning at the final recurrent step of phase 1 and optional refinement.
    Research mode enforces at least one post-micro refinement step so the final
    returned logits incorporate micro-plan feedback.
    """
    if max_recurrent_steps < 1:
        raise ValueError("max_recurrent_steps must be >= 1")
    if post_microplan_refinement_steps < 0:
        raise ValueError("post_microplan_refinement_steps must be >= 0")

    if use_research_microplan:
        if root_fens is None:
            raise ValueError("root_fens is required when use_research_microplan=True")
        effective_post_microplan_refinement_steps = max(post_microplan_refinement_steps, 1)
        return research_inference_with_microplan(
            planner,
            board_batch,
            root_fens,
            min_steps_before_micro_trigger=1,
            min_steps_before_halting=1,
            max_recurrent_steps_before_micro=max_recurrent_steps,
            halting_check=lambda _s, _o: False,
            micro_trigger=lambda step, _o: step >= max_recurrent_steps,
            uncertainty_micro_trigger_threshold=None,
            post_microplan_refinement_steps=effective_post_microplan_refinement_steps,
        )

    stop_after = halting_check
    if stop_after is None:
        stop_after = lambda step, _o: step >= max_recurrent_steps

    return adaptive_recurrent_inference(
        planner,
        board_batch,
        min_steps=1,
        max_steps=max_recurrent_steps,
        halting_prob_threshold=halting_prob_threshold,
        halting_check=stop_after,
    )


@dataclass
class ModelMoveSelector:
    """Selects a UCI move using the planner and legal masked policy argmax.

    Implements :class:`~neuralchessengine.selfplay.arena.MoveSelector` (``select_move``).
    """

    planner: RecurrentPlanner
    device: torch.device
    max_recurrent_steps: int = 4
    history_len: int = 8
    use_research_microplan: bool = False
    post_microplan_refinement_steps: int = 0

    def select_move(self, board: chess.Board) -> str:
        if not board.legal_moves:
            raise ValueError("Board has no legal moves; cannot select a move")

        position = historical_position_from_board(board, self.history_len)
        batch = encode_history_positions([position], history_len=self.history_len).to(self.device)
        self.planner.eval()

        root_fens = [board.fen()] if self.use_research_microplan else None
        with torch.no_grad():
            result = run_single_position_inference(
                self.planner,
                batch,
                max_recurrent_steps=self.max_recurrent_steps,
                use_research_microplan=self.use_research_microplan,
                root_fens=root_fens,
                post_microplan_refinement_steps=self.post_microplan_refinement_steps,
            )

        policy = result.outputs.policy_logits[0]
        legal = batch.legal_move_mask[0].to(policy.device)
        return uci_from_masked_policy_argmax(policy, legal)


def select_uci_move_with_limits(
    planner: RecurrentPlanner,
    board: chess.Board,
    limits: ComputeLimits,
    *,
    device: torch.device | None = None,
    history_len: int = 8,
    default_steps: int = 4,
    max_recurrent_cap: int = 32,
) -> str:
    """Run masked-argmax selection using a :class:`~neuralchessengine.engine.uci.ComputeLimits` budget."""
    dev = device or torch.device("cpu")
    budget = uci_compute_limits_to_model_inference(
        limits,
        board=board,
        default_steps=default_steps,
        max_recurrent_cap=max_recurrent_cap,
    )
    selector = ModelMoveSelector(
        planner,
        device=dev,
        max_recurrent_steps=budget.max_recurrent_steps,
        history_len=history_len,
        use_research_microplan=budget.use_research_microplan,
        post_microplan_refinement_steps=budget.post_microplan_refinement_steps,
    )
    return selector.select_move(board)


def infer_uci_move(
    planner: RecurrentPlanner,
    fen: str,
    *,
    device: torch.device | None = None,
    max_recurrent_steps: int = 4,
    history_len: int = 8,
    use_research_microplan: bool = False,
    post_microplan_refinement_steps: int = 0,
    limits: ComputeLimits | None = None,
    max_recurrent_cap: int = 32,
) -> str:
    """Encode ``fen``, run inference, return one UCI move (legal masked argmax).

    When ``limits`` is set, recurrent/micro-plan knobs come from
    :func:`~neuralchessengine.runtime.uci_compute_mapping.uci_compute_limits_to_model_inference`
    (``max_recurrent_steps`` is used only as ``default_steps`` for that mapper).
    Explicit research overrides are rejected in that mode so the call cannot
    silently ignore them.
    """
    dev = device or torch.device("cpu")
    board = chess.Board(fen)
    if limits is not None:
        if use_research_microplan or post_microplan_refinement_steps != 0:
            raise ValueError(
                "infer_uci_move does not combine ComputeLimits with explicit research overrides; "
                "adjust the limits mapping instead"
            )
        return select_uci_move_with_limits(
            planner,
            board,
            limits,
            device=dev,
            history_len=history_len,
            default_steps=max_recurrent_steps,
            max_recurrent_cap=max_recurrent_cap,
        )
    selector = ModelMoveSelector(
        planner,
        device=dev,
        max_recurrent_steps=max_recurrent_steps,
        history_len=history_len,
        use_research_microplan=use_research_microplan,
        post_microplan_refinement_steps=post_microplan_refinement_steps,
    )
    return selector.select_move(board)
