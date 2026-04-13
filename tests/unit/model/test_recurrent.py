from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_recurrent_planner_returns_per_step_policy_and_halting_traces() -> None:
    batch = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3))
    outputs = model(batch)

    assert outputs.policy_logits.shape == (2, batch.legal_move_mask.shape[1])
    assert outputs.step_policy_logits.shape == (3, 2, batch.legal_move_mask.shape[1])
    assert outputs.uncertainty.shape == (2,)
    assert outputs.step_halting_logits.shape == (3, 2)
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_recurrent_planner_returns_per_step_policy_and_halting_traces() -> None:
    batch = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3))
    outputs = model(batch)

    assert outputs.policy_logits.shape == (2, batch.legal_move_mask.shape[1])
    assert outputs.step_policy_logits.shape == (3, 2, batch.legal_move_mask.shape[1])
    assert outputs.uncertainty.shape == (2,)
    assert outputs.step_halting_logits.shape == (3, 2)
