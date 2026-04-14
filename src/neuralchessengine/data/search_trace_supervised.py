from pathlib import Path

import chess
import torch

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import MOVE_VOCAB, move_to_index
from neuralchessengine.data.batch import collate_trace_batch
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


def _deepest_policy_index(record: SearchTraceRecord, selected_snapshots) -> int:
    deepest_top_move = selected_snapshots[-1].ranked_moves[0]
    legal_moves = {move.uci() for move in chess.Board(record.fen).legal_moves}
    if deepest_top_move not in legal_moves:
        raise ValueError(f"deepest top-ranked move {deepest_top_move} is illegal for trace position {record.fen}")
    return move_to_index(deepest_top_move)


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
    policy_indices = torch.tensor(
        [_deepest_policy_index(record, snapshots) for record, snapshots in zip(records, selected_snapshots)],
        dtype=torch.long,
    )
    return collate_trace_batch(
        board=encode_fens([record.fen for record in records]),
        policy_indices=policy_indices,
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
    )


def load_search_trace_supervised_batch(path: Path) -> TraceBatch:
    return build_search_trace_supervised_batch(load_search_trace_records(path))
