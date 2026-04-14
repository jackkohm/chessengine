from pathlib import Path

import chess
import torch

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import MOVE_VOCAB, move_to_index
from neuralchessengine.data.batch import TOP_N_POLICY_TARGET_COUNT, collate_trace_batch
from neuralchessengine.data.search_trace import SearchTraceRecord, load_search_trace_records
from neuralchessengine.data.schema import TraceBatch


def _selected_snapshots(record: SearchTraceRecord):
    if len(record.snapshots) < 2:
        raise ValueError("search trace supervised batches require at least two snapshots per record")
    budgets = [snapshot.budget for snapshot in record.snapshots]
    if budgets != sorted(budgets) or len(set(budgets)) != len(budgets):
        raise ValueError("search trace snapshots must have strictly increasing budgets")
    for snapshot in record.snapshots:
        if not snapshot.ranked_moves:
            raise ValueError("search trace snapshots must provide at least one ranked move")
    return record.snapshots


def _legal_move_set(record: SearchTraceRecord) -> set[str]:
    return {move.uci() for move in chess.Board(record.fen).legal_moves}


def _validate_ranked_move(record: SearchTraceRecord, move_uci: str, legal_moves: set[str], *, label: str) -> None:
    try:
        chess.Move.from_uci(move_uci)
    except ValueError as exc:
        raise ValueError(f"{label} {move_uci} is not valid UCI for trace position {record.fen}") from exc
    try:
        move_to_index(move_uci)
    except KeyError as exc:
        raise ValueError(f"{label} {move_uci} is not in move vocab for trace position {record.fen}") from exc
    if move_uci not in legal_moves:
        raise ValueError(f"{label} {move_uci} is illegal for trace position {record.fen}")


def _validate_top_ranked_moves(record: SearchTraceRecord, selected_snapshots) -> None:
    legal_moves = _legal_move_set(record)
    final_snapshot_idx = len(selected_snapshots) - 1
    for snapshot_idx, snapshot in enumerate(selected_snapshots):
        top_move = snapshot.ranked_moves[0]
        label = "deepest top-ranked move" if snapshot_idx == final_snapshot_idx else "top-ranked move"
        _validate_ranked_move(record, top_move, legal_moves, label=label)


def _validate_deepest_top_n_ranked_moves(record: SearchTraceRecord, selected_snapshots) -> None:
    legal_moves = _legal_move_set(record)
    deepest_ranked_moves = selected_snapshots[-1].ranked_moves[:TOP_N_POLICY_TARGET_COUNT]
    if len(set(deepest_ranked_moves)) != len(deepest_ranked_moves):
        raise ValueError(f"deepest top-N ranked moves must be unique for trace position {record.fen}")
    for move_uci in deepest_ranked_moves[1:]:
        _validate_ranked_move(record, move_uci, legal_moves, label="deepest ranked move")


def _deepest_policy_index(record: SearchTraceRecord, selected_snapshots) -> int:
    return move_to_index(selected_snapshots[-1].ranked_moves[0])


def _deepest_top_n_targets(selected_snapshots) -> tuple[list[int], list[bool]]:
    indices = [0] * TOP_N_POLICY_TARGET_COUNT
    mask = [False] * TOP_N_POLICY_TARGET_COUNT
    for rank_idx, move_uci in enumerate(selected_snapshots[-1].ranked_moves[:TOP_N_POLICY_TARGET_COUNT]):
        indices[rank_idx] = move_to_index(move_uci)
        mask[rank_idx] = True
    return indices, mask


def _uncertainty_target(selected_snapshots) -> float:
    top_moves = [snapshot.ranked_moves[0] for snapshot in selected_snapshots]
    changes = sum(previous != current for previous, current in zip(top_moves, top_moves[1:]))
    return changes / float(len(top_moves) - 1)


def _halting_target(selected_snapshots) -> float:
    return float(selected_snapshots[-1].ranked_moves[0] == selected_snapshots[-2].ranked_moves[0])


def build_search_trace_supervised_batch(records: list[SearchTraceRecord]) -> TraceBatch:
    if not records:
        raise ValueError("build_search_trace_supervised_batch requires at least one record")

    selected_snapshots = [_selected_snapshots(record) for record in records]
    for record, snapshots in zip(records, selected_snapshots):
        _validate_top_ranked_moves(record, snapshots)
        _validate_deepest_top_n_ranked_moves(record, snapshots)
    policy_indices = torch.tensor(
        [_deepest_policy_index(record, snapshots) for record, snapshots in zip(records, selected_snapshots)],
        dtype=torch.long,
    )
    top_n_targets = [_deepest_top_n_targets(snapshots) for snapshots in selected_snapshots]
    return collate_trace_batch(
        board=encode_fens([record.fen for record in records]),
        policy_indices=policy_indices,
        top_n_policy_indices=torch.tensor([indices for indices, _ in top_n_targets], dtype=torch.long),
        top_n_policy_mask=torch.tensor([mask for _, mask in top_n_targets], dtype=torch.bool),
        wdl_targets=torch.tensor([record.wdl for record in records], dtype=torch.float32),
        mate_distance_targets=torch.tensor([record.mate_distance for record in records], dtype=torch.float32),
        conversion_targets=torch.tensor([record.conversion for record in records], dtype=torch.float32),
        move_quality_targets=torch.tensor([record.move_quality for record in records], dtype=torch.float32),
        collapse_targets=torch.tensor([record.collapse for record in records], dtype=torch.float32),
        uncertainty_targets=torch.tensor(
            [_uncertainty_target(snapshots) for snapshots in selected_snapshots],
            dtype=torch.float32,
        ),
        halting_targets=torch.tensor(
            [_halting_target(snapshots) for snapshots in selected_snapshots],
            dtype=torch.float32,
        ),
        vocab_size=len(MOVE_VOCAB),
        motif_targets=torch.tensor([record.motif_multi_hot for record in records], dtype=torch.float32),
        motif_mask=torch.tensor([record.motif_matched_puzzle for record in records], dtype=torch.bool),
    )


def load_search_trace_supervised_batch(path: Path) -> TraceBatch:
    return build_search_trace_supervised_batch(load_search_trace_records(path))
