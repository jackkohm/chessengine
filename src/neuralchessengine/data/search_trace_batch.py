from dataclasses import dataclass

import torch
import torch.nn.functional as F

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import MOVE_VOCAB, move_to_index
from neuralchessengine.board.state import BoardBatch
from neuralchessengine.data.search_trace import SearchTraceRecord


@dataclass(frozen=True)
class SearchTraceBatch:
    board: BoardBatch
    policy_targets: torch.Tensor
    step_policy_targets: torch.Tensor
    wdl_targets: torch.Tensor
    move_quality_targets: torch.Tensor
    collapse_targets: torch.Tensor
    uncertainty_targets: torch.Tensor
    halting_targets: torch.Tensor

    def to(self, device: torch.device) -> "SearchTraceBatch":
        return SearchTraceBatch(
            board=self.board.to(device),
            policy_targets=self.policy_targets.to(device),
            step_policy_targets=self.step_policy_targets.to(device),
            wdl_targets=self.wdl_targets.to(device),
            move_quality_targets=self.move_quality_targets.to(device),
            collapse_targets=self.collapse_targets.to(device),
            uncertainty_targets=self.uncertainty_targets.to(device),
            halting_targets=self.halting_targets.to(device),
        )


def _one_hot(indices: list[int]) -> torch.Tensor:
    return F.one_hot(torch.tensor(indices, dtype=torch.long), num_classes=len(MOVE_VOCAB)).to(torch.float32)


def _derive_uncertainty_targets(records: list[SearchTraceRecord]) -> torch.Tensor:
    values = []
    for record in records:
        top_moves = [snapshot.ranked_moves[0] for snapshot in record.snapshots]
        changes = sum(previous != current for previous, current in zip(top_moves, top_moves[1:]))
        values.append(changes / max(1, len(top_moves) - 1))
    return torch.tensor(values, dtype=torch.float32)


def _derive_halting_targets(records: list[SearchTraceRecord]) -> torch.Tensor:
    values = []
    for record in records:
        if len(record.snapshots) < 2:
            values.append(1.0)
        else:
            values.append(float(record.snapshots[-1].ranked_moves[0] == record.snapshots[-2].ranked_moves[0]))
    return torch.tensor(values, dtype=torch.float32)


def build_search_trace_batch(records: list[SearchTraceRecord], num_recurrent_steps: int) -> SearchTraceBatch:
    if not records:
        raise ValueError("build_search_trace_batch requires at least one record")
    if any(len(record.snapshots) < num_recurrent_steps for record in records):
        raise ValueError("every search trace record must provide enough budget snapshots")

    board = encode_fens([record.fen for record in records])
    step_policy_targets = []
    for step_idx in range(num_recurrent_steps):
        indices = [move_to_index(record.snapshots[step_idx].ranked_moves[0]) for record in records]
        step_policy_targets.append(_one_hot(indices))

    return SearchTraceBatch(
        board=board,
        policy_targets=step_policy_targets[-1],
        step_policy_targets=torch.stack(step_policy_targets, dim=0),
        wdl_targets=torch.tensor([record.wdl for record in records], dtype=torch.float32),
        move_quality_targets=torch.tensor([record.move_quality for record in records], dtype=torch.float32),
        collapse_targets=torch.tensor([record.collapse for record in records], dtype=torch.float32),
        uncertainty_targets=_derive_uncertainty_targets(records),
        halting_targets=_derive_halting_targets(records),
    )
