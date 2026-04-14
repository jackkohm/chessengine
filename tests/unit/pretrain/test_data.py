import torch

from neuralchessengine.board.encoding import MASK_TOKEN
from neuralchessengine.board.move_vocab import MOVE_VOCAB
from neuralchessengine.pretrain.data import build_pretrain_batch


def test_build_pretrain_batch_masks_occupied_squares_and_derives_targets() -> None:
    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    ]

    batch = build_pretrain_batch(fens, mask_probability=0.5, seed=7)

    assert batch.board.square_tokens.shape == (2, 64)
    assert batch.masked_square_targets.shape == (2, 64)
    assert batch.masked_square_mask.shape == (2, 64)
    assert batch.masked_square_mask.any(dim=1).all()
    assert torch.equal(
        batch.masked_square_targets[batch.masked_square_mask],
        batch.original_square_tokens[batch.masked_square_mask],
    )
    assert torch.all(batch.board.square_tokens[batch.masked_square_mask] == MASK_TOKEN)
    assert batch.legal_move_targets.shape == (2, len(MOVE_VOCAB))
    assert batch.attack_map_targets.shape == (2, 64, 2)
