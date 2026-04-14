from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_recurrent_planner_emits_branch_reply_and_branch_wdl_logits() -> None:
    board = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3, num_branches=2))

    outputs = model(board)

    assert outputs.branch_reply_logits.shape == (2, 2, board.legal_move_mask.shape[1])
    assert outputs.branch_wdl_logits.shape == (2, 2, 3)
