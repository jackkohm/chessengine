import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_recurrent_planner_emits_branch_logits() -> None:
    board = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3, num_branches=2, branch_continuation_buckets=17))

    outputs = model(board)

    assert outputs.branch_move_logits.shape == (2, 2, board.legal_move_mask.shape[1])
    assert outputs.branch_hazard_logits.shape == (2, 2)
    assert outputs.branch_continuation_logits.shape == (2, 2, 17)
    assert outputs.branch_diversity.shape == (2, 2)


def test_branch_move_logits_are_finite_only_on_legal_moves() -> None:
    board = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3, num_branches=2))

    outputs = model(board)

    expanded_legal = board.legal_move_mask.unsqueeze(1).expand(-1, outputs.branch_move_logits.shape[1], -1)
    assert torch.isfinite(outputs.branch_move_logits[expanded_legal]).all()
    assert torch.isneginf(outputs.branch_move_logits[~expanded_legal]).all()
