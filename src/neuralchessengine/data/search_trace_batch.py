import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

import chess

import torch
import torch.nn.functional as F

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import MOVE_VOCAB, legal_move_mask, move_to_index
from neuralchessengine.board.state import BoardBatch
from neuralchessengine.data.search_trace import SearchTraceRecord


@dataclass(frozen=True)
class SearchTraceBatch:
    board: BoardBatch
    policy_targets: torch.Tensor
    step_policy_targets: torch.Tensor
    step_policy_mask: torch.Tensor
    search_sensitivity_mask: torch.Tensor
    step_search_sensitivity_mask: torch.Tensor
    rank_stability_targets: torch.Tensor
    improvement_targets: torch.Tensor
    step_rank_stability_targets: torch.Tensor
    step_improvement_targets: torch.Tensor
    branch_move_targets: torch.Tensor
    branch_reply_targets: torch.Tensor
    branch_reply_legal_masks: torch.Tensor
    branch_hazard_targets: torch.Tensor
    branch_continuation_targets: torch.Tensor
    branch_continuation_bucket_count: int
    branch_wdl_targets: torch.Tensor
    branch_diversity_targets: torch.Tensor
    branch_uncertainty_targets: torch.Tensor
    wdl_targets: torch.Tensor
    mate_distance_targets: torch.Tensor
    conversion_targets: torch.Tensor
    move_quality_targets: torch.Tensor
    collapse_targets: torch.Tensor
    uncertainty_targets: torch.Tensor
    halting_targets: torch.Tensor
    halting_benefit_targets: torch.Tensor
    step_halting_targets: torch.Tensor
    step_halting_mask: torch.Tensor
    step_halting_benefit_targets: torch.Tensor
    motif_targets: torch.Tensor
    motif_mask: torch.Tensor
    move_criticality_targets: torch.Tensor

    def to(self, device: torch.device) -> "SearchTraceBatch":
        return SearchTraceBatch(
            board=self.board.to(device),
            policy_targets=self.policy_targets.to(device),
            step_policy_targets=self.step_policy_targets.to(device),
            step_policy_mask=self.step_policy_mask.to(device),
            search_sensitivity_mask=self.search_sensitivity_mask.to(device),
            step_search_sensitivity_mask=self.step_search_sensitivity_mask.to(device),
            rank_stability_targets=self.rank_stability_targets.to(device),
            improvement_targets=self.improvement_targets.to(device),
            step_rank_stability_targets=self.step_rank_stability_targets.to(device),
            step_improvement_targets=self.step_improvement_targets.to(device),
            branch_move_targets=self.branch_move_targets.to(device),
            branch_reply_targets=self.branch_reply_targets.to(device),
            branch_reply_legal_masks=self.branch_reply_legal_masks.to(device),
            branch_hazard_targets=self.branch_hazard_targets.to(device),
            branch_continuation_targets=self.branch_continuation_targets.to(device),
            branch_continuation_bucket_count=self.branch_continuation_bucket_count,
            branch_wdl_targets=self.branch_wdl_targets.to(device),
            branch_diversity_targets=self.branch_diversity_targets.to(device),
            branch_uncertainty_targets=self.branch_uncertainty_targets.to(device),
            wdl_targets=self.wdl_targets.to(device),
            mate_distance_targets=self.mate_distance_targets.to(device),
            conversion_targets=self.conversion_targets.to(device),
            move_quality_targets=self.move_quality_targets.to(device),
            collapse_targets=self.collapse_targets.to(device),
            uncertainty_targets=self.uncertainty_targets.to(device),
            halting_targets=self.halting_targets.to(device),
            halting_benefit_targets=self.halting_benefit_targets.to(device),
            step_halting_targets=self.step_halting_targets.to(device),
            step_halting_mask=self.step_halting_mask.to(device),
            step_halting_benefit_targets=self.step_halting_benefit_targets.to(device),
            motif_targets=self.motif_targets.to(device),
            motif_mask=self.motif_mask.to(device),
            move_criticality_targets=self.move_criticality_targets.to(device),
        )


def _one_hot(indices: list[int]) -> torch.Tensor:
    return F.one_hot(torch.tensor(indices, dtype=torch.long), num_classes=len(MOVE_VOCAB)).to(torch.float32)


def _selected_snapshots(record: SearchTraceRecord, num_recurrent_steps: int):
    selected = record.snapshots[:num_recurrent_steps]
    if not selected:
        raise ValueError("every search trace record must provide at least one budget snapshot")
    budgets = [snapshot.budget for snapshot in selected]
    if budgets != sorted(budgets) or len(set(budgets)) != len(budgets):
        raise ValueError("search trace snapshots must have strictly increasing budgets")
    return selected


def _validate_budget_schedule(records: list[SearchTraceRecord], num_recurrent_steps: int):
    expected: tuple[int, ...] = ()
    for record in records:
        current = tuple(snapshot.budget for snapshot in _selected_snapshots(record, num_recurrent_steps))
        overlap = min(len(expected), len(current))
        if overlap and current[:overlap] != expected[:overlap]:
            raise ValueError("every search trace record must share the same selected budget schedule")
        if len(current) > len(expected):
            expected = current
    return expected


def _adjacent_top_move_churn_rate(snapshots: Sequence) -> float:
    """Fraction of consecutive budget snapshots where the top-1 move changes (rank churn)."""
    top_moves = [snapshot.ranked_moves[0] for snapshot in snapshots]
    if len(top_moves) < 2:
        return 0.0
    changes = sum(previous != current for previous, current in zip(top_moves, top_moves[1:]))
    return changes / max(1, len(top_moves) - 1)


def _deep_shallow_top_move_disagreement(snapshots: Sequence) -> float:
    """1.0 if the shallowest and deepest snapshots disagree on top-1, else 0.0."""
    if len(snapshots) < 2:
        return 0.0
    return float(snapshots[0].ranked_moves[0] != snapshots[-1].ranked_moves[0])


def derive_move_criticality_targets(selected_snapshots: Sequence[Sequence]) -> torch.Tensor:
    """Bounded [0, 1] supervision: mean of rank churn and deep-vs-shallow top-move disagreement.

    Uses only ``ranked_moves`` from each budget snapshot (same signal family as
    ``uncertainty_targets`` / halting-benefit rank geometry).
    """
    values = []
    for snapshots in selected_snapshots:
        churn = _adjacent_top_move_churn_rate(snapshots)
        disagree = _deep_shallow_top_move_disagreement(snapshots)
        values.append(0.5 * churn + 0.5 * disagree)
    return torch.tensor(values, dtype=torch.float32)


def _derive_uncertainty_targets(selected_snapshots) -> torch.Tensor:
    values = [_adjacent_top_move_churn_rate(snapshots) for snapshots in selected_snapshots]
    return torch.tensor(values, dtype=torch.float32)


def _derive_halting_targets(selected_snapshots) -> torch.Tensor:
    values = []
    for snapshots in selected_snapshots:
        if len(snapshots) < 2:
            values.append(1.0)
        else:
            values.append(float(snapshots[-1].ranked_moves[0] == snapshots[-2].ranked_moves[0]))
    return torch.tensor(values, dtype=torch.float32)


def _rank_in_ranked_moves(ranked_moves: tuple[str, ...], move: str) -> int:
    try:
        return ranked_moves.index(move)
    except ValueError:
        return len(ranked_moves)


def _derive_halting_benefit_targets(selected_snapshots) -> torch.Tensor:
    """Bounded [0, 1] benefit of search: normalized rank improvement for the max-budget top move.

    For each trace, let m be ``snapshots[-1].ranked_moves[0]``. Compare its rank at the
    shallowest vs deepest snapshot in the selected prefix, divided by the maximum rank
    offset possible on the first snapshot's list (``len(ranked_moves) - 1``, at least 1).
    This is the regret avoided by running search to the end of the trace (for that move).
    """
    values = []
    for snapshots in selected_snapshots:
        if len(snapshots) < 2:
            values.append(0.0)
            continue
        champion = snapshots[-1].ranked_moves[0]
        r_first = _rank_in_ranked_moves(snapshots[0].ranked_moves, champion)
        r_last = _rank_in_ranked_moves(snapshots[-1].ranked_moves, champion)
        span = max(1, len(snapshots[0].ranked_moves) - 1)
        raw = (r_first - r_last) / span
        values.append(float(max(0.0, min(1.0, raw))))
    return torch.tensor(values, dtype=torch.float32)


def _derive_step_halting_benefit(selected_snapshots: list, num_steps: int) -> torch.Tensor:
    """Per-step marginal benefit for the eventual champion move (adjacent budget snapshots)."""
    batch_size = len(selected_snapshots)
    targets = torch.zeros(num_steps, batch_size, dtype=torch.float32)
    for b, snaps in enumerate(selected_snapshots):
        if len(snaps) < 2:
            continue
        champion = snaps[-1].ranked_moves[0]
        for t in range(1, min(num_steps, len(snaps))):
            r_from = _rank_in_ranked_moves(snaps[t - 1].ranked_moves, champion)
            r_to = _rank_in_ranked_moves(snaps[t].ranked_moves, champion)
            span = max(1, len(snaps[t - 1].ranked_moves) - 1)
            raw = (r_from - r_to) / span
            targets[t, b] = float(max(0.0, min(1.0, raw)))
    return targets


def _rank_maps(selected_snapshots):
    return [{move: rank for rank, move in enumerate(snapshot.ranked_moves)} for snapshot in selected_snapshots]


def _derive_rank_stability_targets(selected_snapshots) -> torch.Tensor:
    dense_targets = []
    for snapshots in selected_snapshots:
        ranks = _rank_maps(snapshots)
        target = torch.zeros(len(MOVE_VOCAB), dtype=torch.float32)
        tracked_moves = set().union(*[set(rank_map) for rank_map in ranks])
        for move in tracked_moves:
            first_rank = ranks[0].get(move, len(MOVE_VOCAB))
            final_rank = ranks[-1].get(move, len(MOVE_VOCAB))
            previous_rank = ranks[-2].get(move, len(MOVE_VOCAB)) if len(ranks) > 1 else final_rank
            target[move_to_index(move)] = float(final_rank == previous_rank and final_rank <= first_rank)
        dense_targets.append(target)
    return torch.stack(dense_targets, dim=0)


def _derive_improvement_targets(selected_snapshots) -> torch.Tensor:
    dense_targets = []
    for snapshots in selected_snapshots:
        ranks = _rank_maps(snapshots)
        target = torch.zeros(len(MOVE_VOCAB), dtype=torch.float32)
        if len(ranks) < 2:
            dense_targets.append(target)
            continue
        tracked_moves = set().union(*[set(rank_map) for rank_map in ranks])
        for move in tracked_moves:
            first_rank = ranks[0].get(move, len(MOVE_VOCAB))
            best_later_rank = min(rank_map.get(move, len(MOVE_VOCAB)) for rank_map in ranks[1:])
            target[move_to_index(move)] = float(best_later_rank < first_rank)
        dense_targets.append(target)
    return torch.stack(dense_targets, dim=0)


def _derive_search_sensitivity_mask(selected_snapshots) -> torch.Tensor:
    dense_masks = []
    for snapshots in selected_snapshots:
        mask = torch.zeros(len(MOVE_VOCAB), dtype=torch.bool)
        tracked_moves = set().union(*[set(snapshot.ranked_moves) for snapshot in snapshots])
        for move in tracked_moves:
            mask[move_to_index(move)] = True
        dense_masks.append(mask)
    return torch.stack(dense_masks, dim=0)


def _derive_step_halting(selected_snapshots: list, num_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = len(selected_snapshots)
    targets = torch.zeros(num_steps, batch_size, dtype=torch.float32)
    mask = torch.zeros(num_steps, batch_size, dtype=torch.bool)
    for b, snaps in enumerate(selected_snapshots):
        for t in range(1, min(num_steps, len(snaps))):
            mask[t, b] = True
            targets[t, b] = float(snaps[t].ranked_moves[0] == snaps[t - 1].ranked_moves[0])
    return targets, mask


def _derive_step_rank_stability_targets(selected_snapshots, num_steps: int) -> torch.Tensor:
    batch_size = len(selected_snapshots)
    layers = []
    for t in range(num_steps):
        layer = torch.zeros(batch_size, len(MOVE_VOCAB), dtype=torch.float32)
        for batch_idx, snapshots in enumerate(selected_snapshots):
            if len(snapshots) <= t:
                continue
            layer[batch_idx] = _derive_rank_stability_targets([snapshots[0 : t + 1]])[0]
        layers.append(layer)
    return torch.stack(layers, dim=0)


def _derive_step_improvement_targets(selected_snapshots, num_steps: int) -> torch.Tensor:
    batch_size = len(selected_snapshots)
    layers = []
    for t in range(num_steps):
        layer = torch.zeros(batch_size, len(MOVE_VOCAB), dtype=torch.float32)
        for batch_idx, snapshots in enumerate(selected_snapshots):
            if len(snapshots) <= t:
                continue
            layer[batch_idx] = _derive_improvement_targets([snapshots[0 : t + 1]])[0]
        layers.append(layer)
    return torch.stack(layers, dim=0)


def _derive_step_search_sensitivity_mask(selected_snapshots, num_steps: int) -> torch.Tensor:
    batch_size = len(selected_snapshots)
    layers = []
    for t in range(num_steps):
        layer = torch.zeros(batch_size, len(MOVE_VOCAB), dtype=torch.bool)
        for batch_idx, snapshots in enumerate(selected_snapshots):
            if len(snapshots) <= t:
                continue
            layer[batch_idx] = _derive_search_sensitivity_mask([snapshots[0 : t + 1]])[0]
        layers.append(layer)
    return torch.stack(layers, dim=0)


def _policy_targets(selected_snapshots, num_steps: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = len(selected_snapshots)
    step_targets = torch.zeros(num_steps, batch_size, len(MOVE_VOCAB), dtype=torch.float32)
    step_mask = torch.zeros(num_steps, batch_size, dtype=torch.bool)
    final_indices: list[int] = []
    for batch_idx, snapshots in enumerate(selected_snapshots):
        final_indices.append(move_to_index(snapshots[-1].ranked_moves[0]))
        for step_idx, snapshot in enumerate(snapshots):
            step_mask[step_idx, batch_idx] = True
            step_targets[step_idx, batch_idx, move_to_index(snapshot.ranked_moves[0])] = 1.0
    return _one_hot(final_indices), step_targets, step_mask


def _post_reply_continuation_bucket(board: chess.Board, num_buckets: int) -> int:
    if num_buckets < 1:
        raise ValueError("branch continuation buckets must be at least 1")
    ep_square = chess.square_name(board.ep_square) if board.ep_square is not None else "-"
    # Hash the post-reply continuation state using the legal-position fields that
    # define future play, while ignoring move clocks that do not change semantics.
    state_key = " ".join((board.board_fen(), "w" if board.turn else "b", board.castling_xfen(), ep_square))
    digest = hashlib.blake2b(state_key.encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % num_buckets


def _branch_diversity_targets(branch_continuation_targets: torch.Tensor) -> torch.Tensor:
    if branch_continuation_targets.ndim != 2:
        raise ValueError("branch diversity targets require [batch, num_branches] continuation codes")
    batch_size, num_branches = branch_continuation_targets.shape
    if num_branches <= 1:
        return torch.zeros((batch_size, num_branches), dtype=torch.float32)
    different_bucket = branch_continuation_targets.unsqueeze(-1) != branch_continuation_targets.unsqueeze(-2)
    same_branch = torch.eye(num_branches, dtype=torch.bool).unsqueeze(0)
    return (different_bucket & ~same_branch).to(torch.float32).sum(dim=-1) / float(num_branches - 1)


def _branch_targets(records: list[SearchTraceRecord], num_branches: int, branch_continuation_buckets: int):
    move_targets = []
    reply_targets = []
    reply_legal_masks = []
    hazard_targets = []
    continuation_targets = []
    wdl_targets = []
    for record in records:
        if len(record.branches) < num_branches:
            raise ValueError("every search trace record must provide enough branch targets")
        legal_moves = {move.uci() for move in chess.Board(record.fen).legal_moves}
        selected_branches = record.branches[:num_branches]
        root_board = chess.Board(record.fen)
        for branch in selected_branches:
            if branch.move not in legal_moves:
                raise ValueError(f"branch move {branch.move} is illegal for trace position {record.fen}")
        move_indices = [move_to_index(branch.move) for branch in selected_branches]
        move_targets.append(F.one_hot(torch.tensor(move_indices), num_classes=len(MOVE_VOCAB)).to(torch.float32))
        reply_target_rows = []
        reply_legal_rows = []
        reply_wdl_rows = []
        continuation_code_rows = []
        for branch in selected_branches:
            child = root_board.copy(stack=False)
            child.push(chess.Move.from_uci(branch.move))
            child_reply_mask = torch.from_numpy(legal_move_mask(child))
            reply_idx = move_to_index(branch.reply_move)
            if not bool(child_reply_mask[reply_idx].item()):
                raise ValueError(
                    f"branch reply move {branch.reply_move} is illegal after {branch.move} in {record.fen}"
                )
            reply_target_rows.append(
                F.one_hot(torch.tensor(reply_idx), num_classes=len(MOVE_VOCAB)).to(torch.float32)
            )
            reply_legal_rows.append(child_reply_mask)
            reply_wdl_rows.append(torch.tensor(branch.wdl, dtype=torch.float32))
            child.push(chess.Move.from_uci(branch.reply_move))
            continuation_code_rows.append(_post_reply_continuation_bucket(child, branch_continuation_buckets))
        reply_targets.append(torch.stack(reply_target_rows, dim=0))
        reply_legal_masks.append(torch.stack(reply_legal_rows, dim=0))
        hazard_targets.append(torch.tensor([branch.hazard for branch in selected_branches], dtype=torch.float32))
        continuation_targets.append(torch.tensor(continuation_code_rows, dtype=torch.long))
        wdl_targets.append(torch.stack(reply_wdl_rows, dim=0))
    branch_continuation_targets = torch.stack(continuation_targets, dim=0)
    return (
        torch.stack(move_targets, dim=0),
        torch.stack(reply_targets, dim=0),
        torch.stack(reply_legal_masks, dim=0),
        torch.stack(hazard_targets, dim=0),
        branch_continuation_targets,
        torch.stack(wdl_targets, dim=0),
        _branch_diversity_targets(branch_continuation_targets),
    )


def _branch_uncertainty_targets(branch_wdl_targets: torch.Tensor) -> torch.Tensor:
    safe_targets = branch_wdl_targets.clamp_min(1e-8)
    entropy = -(safe_targets * safe_targets.log()).sum(dim=-1)
    return entropy / math.log(3.0)


def build_search_trace_batch(
    records: list[SearchTraceRecord],
    num_recurrent_steps: int,
    num_branches: int = 2,
    branch_continuation_buckets: int = 64,
) -> SearchTraceBatch:
    if not records:
        raise ValueError("build_search_trace_batch requires at least one record")
    if num_recurrent_steps < 2:
        raise ValueError("search sensitivity targets require at least two budget snapshots")
    if branch_continuation_buckets < 1:
        raise ValueError("build_search_trace_batch requires at least one continuation bucket")

    _validate_budget_schedule(records, num_recurrent_steps)
    selected_snapshots = [_selected_snapshots(record, num_recurrent_steps) for record in records]
    (
        branch_move_targets,
        branch_reply_targets,
        branch_reply_legal_masks,
        branch_hazard_targets,
        branch_continuation_targets,
        branch_wdl_targets,
        branch_diversity_targets,
    ) = _branch_targets(records, num_branches, branch_continuation_buckets)
    board = encode_fens([record.fen for record in records])
    policy_targets, step_policy_targets, step_policy_mask = _policy_targets(selected_snapshots, num_recurrent_steps)
    step_halting_targets, step_halting_mask = _derive_step_halting(selected_snapshots, num_recurrent_steps)
    step_halting_benefit_targets = _derive_step_halting_benefit(selected_snapshots, num_recurrent_steps)

    return SearchTraceBatch(
        board=board,
        policy_targets=policy_targets,
        step_policy_targets=step_policy_targets,
        step_policy_mask=step_policy_mask,
        search_sensitivity_mask=_derive_search_sensitivity_mask(selected_snapshots),
        step_search_sensitivity_mask=_derive_step_search_sensitivity_mask(selected_snapshots, num_recurrent_steps),
        rank_stability_targets=_derive_rank_stability_targets(selected_snapshots),
        improvement_targets=_derive_improvement_targets(selected_snapshots),
        step_rank_stability_targets=_derive_step_rank_stability_targets(selected_snapshots, num_recurrent_steps),
        step_improvement_targets=_derive_step_improvement_targets(selected_snapshots, num_recurrent_steps),
        branch_move_targets=branch_move_targets,
        branch_reply_targets=branch_reply_targets,
        branch_reply_legal_masks=branch_reply_legal_masks,
        branch_hazard_targets=branch_hazard_targets,
        branch_continuation_targets=branch_continuation_targets,
        branch_continuation_bucket_count=branch_continuation_buckets,
        branch_wdl_targets=branch_wdl_targets,
        branch_diversity_targets=branch_diversity_targets,
        branch_uncertainty_targets=_branch_uncertainty_targets(branch_wdl_targets),
        wdl_targets=torch.tensor([record.wdl for record in records], dtype=torch.float32),
        mate_distance_targets=torch.tensor([record.mate_distance for record in records], dtype=torch.float32),
        conversion_targets=torch.tensor([record.conversion for record in records], dtype=torch.float32),
        move_quality_targets=torch.tensor([record.move_quality for record in records], dtype=torch.float32),
        collapse_targets=torch.tensor([record.collapse for record in records], dtype=torch.float32),
        uncertainty_targets=_derive_uncertainty_targets(selected_snapshots),
        halting_targets=_derive_halting_targets(selected_snapshots),
        halting_benefit_targets=_derive_halting_benefit_targets(selected_snapshots),
        step_halting_targets=step_halting_targets,
        step_halting_mask=step_halting_mask,
        step_halting_benefit_targets=step_halting_benefit_targets,
        motif_targets=torch.tensor([record.motif_multi_hot for record in records], dtype=torch.float32),
        motif_mask=torch.tensor([record.motif_matched_puzzle for record in records], dtype=torch.bool),
        move_criticality_targets=derive_move_criticality_targets(selected_snapshots),
    )
