import torch

from neuralchessengine.board.move_vocab import MOVE_VOCAB, move_to_index
from neuralchessengine.data.schema import TraceBatch
from neuralchessengine.data.trace_motifs import TACTICAL_MOTIF_DIM
from neuralchessengine.data.synthetic import build_synthetic_trace_batch


def _assert_trace_batches_equal(a: TraceBatch, b: TraceBatch) -> None:
    assert torch.equal(a.board.square_tokens, b.board.square_tokens)
    assert torch.equal(a.board.global_features, b.board.global_features)
    assert torch.equal(a.board.legal_move_mask, b.board.legal_move_mask)
    assert torch.equal(a.policy_targets, b.policy_targets)
    assert torch.equal(a.top_n_policy_indices, b.top_n_policy_indices)
    assert torch.equal(a.top_n_policy_mask, b.top_n_policy_mask)
    assert torch.equal(a.wdl_targets, b.wdl_targets)
    assert torch.equal(a.mate_distance_targets, b.mate_distance_targets)
    assert torch.equal(a.conversion_targets, b.conversion_targets)
    assert torch.equal(a.move_quality_targets, b.move_quality_targets)
    assert torch.equal(a.collapse_targets, b.collapse_targets)
    assert torch.equal(a.uncertainty_targets, b.uncertainty_targets)
    assert torch.equal(a.halting_targets, b.halting_targets)
    assert torch.equal(a.motif_targets, b.motif_targets)
    assert torch.equal(a.motif_mask, b.motif_mask)


def test_build_synthetic_trace_batch_golden_batch_size_2() -> None:
    """Pins `_TRACE_FIXTURES` row order and label payloads for batch_size=2."""
    batch = build_synthetic_trace_batch(batch_size=2)

    assert int(batch.policy_targets[0].argmax().item()) == move_to_index("c7c5")
    assert int(batch.policy_targets[1].argmax().item()) == move_to_index("g2g3")
    assert batch.top_n_policy_indices.tolist() == [
        [move_to_index("c7c5"), 0, 0],
        [move_to_index("g2g3"), 0, 0],
    ]
    assert batch.top_n_policy_mask.tolist() == [[True, False, False], [True, False, False]]

    expected_wdl = torch.tensor(
        [
            [0.33, 0.34, 0.33],
            [0.10, 0.80, 0.10],
        ],
        dtype=torch.float32,
    )
    assert torch.equal(batch.wdl_targets, expected_wdl)

    expected_mate_distance = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    assert torch.equal(batch.mate_distance_targets, expected_mate_distance)

    expected_conversion = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    assert torch.equal(batch.conversion_targets, expected_conversion)

    expected_move_quality = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    assert torch.equal(batch.move_quality_targets, expected_move_quality)

    expected_collapse = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    assert torch.equal(batch.collapse_targets, expected_collapse)

    expected_uncertainty = torch.tensor([0.35, 0.05], dtype=torch.float32)
    assert torch.equal(batch.uncertainty_targets, expected_uncertainty)

    expected_halting = torch.tensor([0.0, 1.0], dtype=torch.float32)
    assert torch.equal(batch.halting_targets, expected_halting)


def test_synthetic_trace_batch_matches_model_contract() -> None:
    batch_size = 4
    batch = build_synthetic_trace_batch(batch_size=batch_size)

    assert batch.board.square_tokens.shape == (batch_size, 64)
    assert batch.policy_targets.shape == (batch_size, len(MOVE_VOCAB))
    assert batch.top_n_policy_indices.shape == (batch_size, 3)
    assert batch.top_n_policy_mask.shape == (batch_size, 3)
    assert batch.wdl_targets.shape == (batch_size, 3)
    assert batch.mate_distance_targets.shape == (batch_size, 6)
    assert batch.conversion_targets.shape == (batch_size, 4)
    assert batch.move_quality_targets.shape == (batch_size, 8)
    assert batch.collapse_targets.shape == (batch_size, 4)
    assert batch.uncertainty_targets.shape == (batch_size,)
    assert batch.halting_targets.shape == (batch_size,)
    assert batch.motif_targets.shape == (batch_size, TACTICAL_MOTIF_DIM)
    assert batch.motif_mask.shape == (batch_size,)
    assert not batch.motif_mask.any()

    row_sums = batch.policy_targets.sum(dim=1)
    assert torch.allclose(row_sums, torch.ones(batch_size, dtype=torch.float32))
    assert torch.all((batch.policy_targets == 0.0) | (batch.policy_targets == 1.0))


def test_synthetic_policy_argmax_is_legal_for_each_board() -> None:
    batch = build_synthetic_trace_batch(batch_size=4)
    legal = batch.board.legal_move_mask
    for b in range(batch.policy_targets.shape[0]):
        idx = int(batch.policy_targets[b].argmax().item())
        assert bool(legal[b, idx].item())


def test_synthetic_trace_batch_is_deterministic() -> None:
    a = build_synthetic_trace_batch(batch_size=4)
    b = build_synthetic_trace_batch(batch_size=4)
    _assert_trace_batches_equal(a, b)


def test_trace_batch_to_moves_nested_tensors_to_cpu() -> None:
    batch = build_synthetic_trace_batch(batch_size=4)
    device = torch.device("cpu")
    moved = batch.to(device)

    assert moved.policy_targets.device == device
    assert moved.top_n_policy_indices.device == device
    assert moved.top_n_policy_mask.device == device
    assert moved.wdl_targets.device == device
    assert moved.mate_distance_targets.device == device
    assert moved.conversion_targets.device == device
    assert moved.move_quality_targets.device == device
    assert moved.collapse_targets.device == device
    assert moved.uncertainty_targets.device == device
    assert moved.halting_targets.device == device
    assert moved.motif_targets.device == device
    assert moved.motif_mask.device == device

    assert moved.board.square_tokens.device == device
    assert moved.board.global_features.device == device
    assert moved.board.legal_move_mask.device == device

    _assert_trace_batches_equal(moved, batch)
