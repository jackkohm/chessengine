from pathlib import Path

from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_build_search_trace_batch_aligns_budget_steps_and_derives_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    assert batch.board.square_tokens.shape == (2, 64)
    assert batch.step_policy_targets.shape == (3, 2, batch.policy_targets.shape[1])
    assert batch.policy_targets.shape == (2, batch.step_policy_targets.shape[-1])
    assert int(batch.step_policy_targets[0, 0].argmax().item()) == move_to_index("e7e5")
    assert int(batch.policy_targets[0].argmax().item()) == move_to_index("c7c5")
    assert batch.uncertainty_targets.tolist() == [0.5, 0.5]
    assert batch.halting_targets.tolist() == [1.0, 1.0]
