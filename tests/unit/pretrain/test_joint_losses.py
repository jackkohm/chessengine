"""Contract tests for joint Stage 1 pretraining objective."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from neuralchessengine.pretrain.joint import (
    JOINT_IGNORE_INDEX,
    JointPretrainBatch,
    JointPretrainWeights,
    build_joint_pretrain_batch,
    joint_pretrain_loss,
)
from neuralchessengine.pretrain.losses import pretrain_loss


def _minimal_pretrain_batch_like():
    """Minimal tensors matching PretrainBatch layout for one row."""
    return SimpleNamespace(
        masked_square_targets=torch.tensor([[0, 2]], dtype=torch.long),
        masked_square_mask=torch.tensor([[True, False]]),
        legal_move_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        attack_map_targets=torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32),
        material_summary_targets=torch.tensor([[8, 2, 2, 2, 1, 8, 2, 2, 2, 1]], dtype=torch.long),
        king_safety_targets=torch.tensor([[3, 0]], dtype=torch.long),
    )


def _minimal_outputs():
    return SimpleNamespace(
        masked_square_logits=torch.tensor(
            [
                [
                    [3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0] * 13,
                ]
            ],
            dtype=torch.float32,
        ),
        legal_move_logits=torch.tensor([[0.2, -0.1]], dtype=torch.float32),
        attack_map_logits=torch.tensor([[[0.3, -0.2], [0.1, 0.4]]], dtype=torch.float32),
        material_summary_logits=torch.zeros(1, 10, 9, dtype=torch.float32),
        king_safety_logits=torch.zeros(1, 2, 5, dtype=torch.float32),
        drawability_logits=torch.zeros(1, 3, dtype=torch.float32),
        repetition_logits=torch.zeros(1, 3, dtype=torch.float32),
        next_move_logits=torch.zeros(1, 1858, dtype=torch.float32),
        next_in_check_logits=torch.zeros(1, 2, dtype=torch.float32),
        next_irreversible_logits=torch.zeros(1, 2, dtype=torch.float32),
        next_legal_count_bucket_logits=torch.zeros(1, 8, dtype=torch.float32),
    )


def test_joint_pretrain_loss_matches_pretrain_loss_when_only_board_active() -> None:
    b = _minimal_pretrain_batch_like()
    joint_batch = JointPretrainBatch(pretrain=b)
    outputs = _minimal_outputs()
    weights = JointPretrainWeights()

    loss_joint, metrics_joint = joint_pretrain_loss(outputs, joint_batch, weights)
    loss_base, metrics_base = pretrain_loss(outputs, b)

    assert torch.allclose(loss_joint, loss_base)
    for key in (
        "masked_square_loss",
        "legal_move_loss",
        "attack_map_loss",
        "material_summary_loss",
        "king_safety_loss",
    ):
        assert key in metrics_joint
        assert torch.allclose(metrics_joint[key], metrics_base[key])


def test_joint_pretrain_loss_scales_board_terms_by_weights() -> None:
    b = _minimal_pretrain_batch_like()
    joint_batch = JointPretrainBatch(pretrain=b)
    outputs = _minimal_outputs()
    w0 = JointPretrainWeights()
    w1 = JointPretrainWeights(masked_square=2.0, legal_move=0.5)

    loss0, _ = joint_pretrain_loss(outputs, joint_batch, w0)
    loss1, m1 = joint_pretrain_loss(outputs, joint_batch, w1)

    _, m0 = joint_pretrain_loss(outputs, joint_batch, w0)
    expected = (
        2.0 * m0["masked_square_loss"]
        + 0.5 * m0["legal_move_loss"]
        + m0["attack_map_loss"]
        + m0["material_summary_loss"]
        + m0["king_safety_loss"]
    )
    assert torch.allclose(loss1, expected)


def test_joint_pretrain_loss_includes_aux_when_targets_present() -> None:
    b = _minimal_pretrain_batch_like()
    joint_batch = JointPretrainBatch(
        pretrain=b,
        repetition_targets=torch.tensor([1], dtype=torch.long),
        drawability_targets=torch.tensor([0], dtype=torch.long),
        next_move_targets=torch.tensor([42], dtype=torch.long),
        next_in_check_targets=torch.tensor([0], dtype=torch.long),
        next_irreversible_targets=torch.tensor([1], dtype=torch.long),
        next_legal_count_bucket_targets=torch.tensor([3], dtype=torch.long),
    )
    outputs = _minimal_outputs()
    weights = JointPretrainWeights(
        repetition=0.5,
        drawability=1.0,
        next_move=2.0,
        next_in_check=1.0,
        next_irreversible=1.0,
        next_legal_count_bucket=1.0,
    )

    loss, metrics = joint_pretrain_loss(outputs, joint_batch, weights)

    rep = F.cross_entropy(outputs.repetition_logits, joint_batch.repetition_targets)
    dr = F.cross_entropy(outputs.drawability_logits, joint_batch.drawability_targets)
    nm = F.cross_entropy(outputs.next_move_logits, joint_batch.next_move_targets)
    nic = F.cross_entropy(outputs.next_in_check_logits, joint_batch.next_in_check_targets)
    nir = F.cross_entropy(outputs.next_irreversible_logits, joint_batch.next_irreversible_targets)
    nlb = F.cross_entropy(
        outputs.next_legal_count_bucket_logits,
        joint_batch.next_legal_count_bucket_targets,
    )
    _, base_metrics = pretrain_loss(outputs, b)
    base_sum = sum(
        base_metrics[k]
        for k in (
            "masked_square_loss",
            "legal_move_loss",
            "attack_map_loss",
            "material_summary_loss",
            "king_safety_loss",
        )
    )
    expected = base_sum + 0.5 * rep + dr + 2.0 * nm + nic + nir + nlb
    assert torch.allclose(loss, expected)
    assert "repetition_loss" in metrics
    assert "drawability_loss" in metrics
    assert "next_move_loss" in metrics


def test_build_joint_pretrain_batch_shapes_and_ignore_positions() -> None:
    import chess

    from neuralchessengine.board.history import GameHistory

    games = [
        GameHistory(
            start_fen=chess.STARTING_FEN,
            moves=("e2e4", "e7e5"),
        ),
    ]
    batch = build_joint_pretrain_batch(games, mask_probability=0.3, seed=1)
    # start + after e4 + after e5 = 3 positions
    assert batch.pretrain.board.square_tokens.shape[0] == 3
    assert batch.repetition_targets is not None and batch.repetition_targets.shape[0] == 3
    assert batch.drawability_targets is not None and batch.drawability_targets.shape[0] == 3
    assert batch.next_move_targets is not None
    # Last position has no next move: ignored
    assert int(batch.next_move_targets[-1].item()) == -100
    assert int(batch.next_in_check_targets[-1].item()) == -100


def test_joint_metrics_only_include_active_aux_heads() -> None:
    b = _minimal_pretrain_batch_like()
    joint_batch = JointPretrainBatch(
        pretrain=b,
        repetition_targets=torch.tensor([0], dtype=torch.long),
    )
    outputs = _minimal_outputs()
    _, metrics = joint_pretrain_loss(outputs, joint_batch, JointPretrainWeights())
    assert "repetition_loss" in metrics
    assert "next_move_loss" not in metrics
    assert "drawability_loss" not in metrics


def test_joint_pretrain_loss_treats_all_ignored_move_heads_as_zero_loss() -> None:
    b = _minimal_pretrain_batch_like()
    joint_batch = JointPretrainBatch(
        pretrain=b,
        next_move_targets=torch.tensor([JOINT_IGNORE_INDEX], dtype=torch.long),
        next_in_check_targets=torch.tensor([JOINT_IGNORE_INDEX], dtype=torch.long),
        next_irreversible_targets=torch.tensor([JOINT_IGNORE_INDEX], dtype=torch.long),
        next_legal_count_bucket_targets=torch.tensor([JOINT_IGNORE_INDEX], dtype=torch.long),
    )
    outputs = _minimal_outputs()

    loss, metrics = joint_pretrain_loss(outputs, joint_batch, JointPretrainWeights())
    base_loss, _ = pretrain_loss(outputs, b)

    assert torch.isfinite(loss)
    assert torch.allclose(loss, base_loss)
    assert torch.equal(metrics["next_move_loss"], torch.tensor(0.0))
    assert torch.equal(metrics["next_in_check_loss"], torch.tensor(0.0))
    assert torch.equal(metrics["next_irreversible_loss"], torch.tensor(0.0))
    assert torch.equal(metrics["next_legal_count_bucket_loss"], torch.tensor(0.0))


def test_build_joint_pretrain_batch_empty_game_marks_move_heads_ignored() -> None:
    import chess

    from neuralchessengine.board.history import GameHistory

    batch = build_joint_pretrain_batch(
        [GameHistory(start_fen=chess.STARTING_FEN, moves=())],
        mask_probability=0.3,
        seed=1,
    )

    assert batch.pretrain.board.square_tokens.shape[0] == 1
    assert int(batch.next_move_targets[0].item()) == JOINT_IGNORE_INDEX
    assert int(batch.next_in_check_targets[0].item()) == JOINT_IGNORE_INDEX
    assert int(batch.next_irreversible_targets[0].item()) == JOINT_IGNORE_INDEX
    assert int(batch.next_legal_count_bucket_targets[0].item()) == JOINT_IGNORE_INDEX
