from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_recurrent_planner_emits_search_sensitivity_logits() -> None:
    board = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3))

    outputs = model(board)

    assert outputs.rank_stability_logits.shape == (2, board.legal_move_mask.shape[1])
    assert outputs.improvement_logits.shape == (2, board.legal_move_mask.shape[1])
    assert outputs.step_rank_stability_logits.shape == (3, 2, board.legal_move_mask.shape[1])
    assert outputs.step_improvement_logits.shape == (3, 2, board.legal_move_mask.shape[1])
