import chess
import torch

from neuralchessengine.board.encoding import MASK_TOKEN, encode_fens
from neuralchessengine.board.state import BoardBatch
from neuralchessengine.pretrain.schema import PretrainBatch


def build_pretrain_batch(
    fens: list[str],
    mask_probability: float = 0.15,
    seed: int = 0,
) -> PretrainBatch:
    if not fens:
        raise ValueError("build_pretrain_batch requires at least one FEN")
    if not 0.0 <= mask_probability <= 1.0:
        raise ValueError("build_pretrain_batch requires mask_probability in [0, 1]")
    boards = [chess.Board(fen) for fen in fens]
    encoded = encode_fens(fens)
    original_square_tokens = encoded.square_tokens.clone()
    generator = torch.Generator().manual_seed(seed)
    random_mask = torch.rand(original_square_tokens.shape, generator=generator)
    occupied_mask = original_square_tokens != 0
    masked_square_mask = occupied_mask & (random_mask < mask_probability)
    for row_idx in range(masked_square_mask.shape[0]):
        if not masked_square_mask[row_idx].any():
            occupied_indices = torch.nonzero(occupied_mask[row_idx], as_tuple=False)
            if occupied_indices.numel() == 0:
                raise ValueError("build_pretrain_batch requires at least one occupied square per board")
            masked_square_mask[row_idx, int(occupied_indices[0, 0].item())] = True
    masked_square_tokens = original_square_tokens.clone()
    masked_square_tokens[masked_square_mask] = MASK_TOKEN
    attack_map_targets = torch.tensor(
        [
            [
                [
                    float(board.is_attacked_by(chess.WHITE, square)),
                    float(board.is_attacked_by(chess.BLACK, square)),
                ]
                for square in chess.SQUARES
            ]
            for board in boards
        ],
        dtype=torch.float32,
    )
    return PretrainBatch(
        board=BoardBatch(
            square_tokens=masked_square_tokens,
            global_features=encoded.global_features,
            legal_move_mask=encoded.legal_move_mask,
        ),
        original_square_tokens=original_square_tokens,
        masked_square_targets=original_square_tokens,
        masked_square_mask=masked_square_mask,
        legal_move_targets=encoded.legal_move_mask.to(torch.float32),
        attack_map_targets=attack_map_targets,
    )
