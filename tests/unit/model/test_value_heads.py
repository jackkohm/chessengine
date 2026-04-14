from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_recurrent_planner_emits_extended_value_logits() -> None:
    board = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3))

    outputs = model(board)

    assert outputs.mate_distance_logits.shape == (2, 6)
    assert outputs.conversion_logits.shape == (2, 4)
