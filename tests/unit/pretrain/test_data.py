import chess
import torch

from neuralchessengine.board.encoding import MASK_TOKEN
from neuralchessengine.board.move_vocab import MOVE_VOCAB, move_to_index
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
    assert torch.all(batch.original_square_tokens[batch.masked_square_mask] != 0)
    assert batch.legal_move_targets.shape == (2, len(MOVE_VOCAB))
    assert batch.attack_map_targets.shape == (2, 64, 2)
    assert bool(batch.legal_move_targets[0, move_to_index("c7c5")])
    assert not bool(batch.legal_move_targets[0, move_to_index("e2e4")])
    assert batch.attack_map_targets[0, chess.D5, 0].item() == 1.0
    assert batch.attack_map_targets[0, chess.F5, 0].item() == 1.0


def test_build_pretrain_batch_is_deterministic_for_the_same_seed() -> None:
    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    ]

    first = build_pretrain_batch(fens, mask_probability=0.5, seed=7)
    second = build_pretrain_batch(fens, mask_probability=0.5, seed=7)
    third = build_pretrain_batch(fens, mask_probability=0.5, seed=8)

    assert torch.equal(first.board.square_tokens, second.board.square_tokens)
    assert torch.equal(first.masked_square_mask, second.masked_square_mask)
    assert not torch.equal(first.masked_square_mask, third.masked_square_mask)
