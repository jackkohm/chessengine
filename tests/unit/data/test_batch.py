from neuralchessengine.data.synthetic import build_synthetic_trace_batch


def test_synthetic_trace_batch_matches_model_contract() -> None:
    batch = build_synthetic_trace_batch(batch_size=4)

    assert batch.board.square_tokens.shape == (4, 64)
    assert batch.policy_targets.shape[0] == 4
    assert batch.wdl_targets.shape == (4, 3)
    assert batch.move_quality_targets.shape == (4, 8)
    assert batch.collapse_targets.shape == (4, 4)
    assert batch.uncertainty_targets.shape == (4,)
    assert batch.halting_targets.shape == (4,)
