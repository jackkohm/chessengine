import chess
import torch

from neuralchessengine.board.encoding import MASK_TOKEN, encode_fens
from neuralchessengine.board.state import BoardBatch
from neuralchessengine.pretrain.schema import PretrainBatch

_MATERIAL_ORDER = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
)


def _material_summary_targets(boards: list[chess.Board]) -> torch.Tensor:
    rows = []
    for board in boards:
        row = []
        for color in (chess.WHITE, chess.BLACK):
            for piece_type in _MATERIAL_ORDER:
                row.append(min(len(board.pieces(piece_type, color)), 8))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long)


def _king_zone(square: chess.Square) -> set[chess.Square]:
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    zone = set()
    for file_delta in (-1, 0, 1):
        for rank_delta in (-1, 0, 1):
            next_file = file_idx + file_delta
            next_rank = rank_idx + rank_delta
            if 0 <= next_file < 8 and 0 <= next_rank < 8:
                zone.add(chess.square(next_file, next_rank))
    return zone


def _king_safety_targets(boards: list[chess.Board]) -> torch.Tensor:
    rows = []
    for board in boards:
        row = []
        for color in (chess.WHITE, chess.BLACK):
            king_square = board.king(color)
            if king_square is None:
                raise ValueError("build_pretrain_batch requires both kings to be present")
            enemy = not color
            attacked = sum(int(board.is_attacked_by(enemy, square)) for square in _king_zone(king_square))
            row.append(min(attacked, 4))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long)


def build_pretrain_batch_from_board_batch(
    encoded: BoardBatch,
    boards: list[chess.Board],
    mask_probability: float = 0.15,
    seed: int = 0,
) -> PretrainBatch:
    """Apply masking and board-level supervision to an encoded batch (FEN or history-aware)."""
    if encoded.square_tokens.shape[0] != len(boards):
        raise ValueError("encoded batch row count must match boards length")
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
            history_tokens=encoded.history_tokens,
            history_mask=encoded.history_mask,
            history_irreversible=encoded.history_irreversible,
        ),
        original_square_tokens=original_square_tokens,
        masked_square_targets=original_square_tokens,
        masked_square_mask=masked_square_mask,
        legal_move_targets=encoded.legal_move_mask.to(torch.float32),
        attack_map_targets=attack_map_targets,
        material_summary_targets=_material_summary_targets(boards),
        king_safety_targets=_king_safety_targets(boards),
    )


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
    return build_pretrain_batch_from_board_batch(encoded, boards, mask_probability, seed)
