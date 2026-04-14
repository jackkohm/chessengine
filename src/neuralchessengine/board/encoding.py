import chess
import numpy as np
import torch

from neuralchessengine.board.move_vocab import legal_move_mask
from neuralchessengine.board.state import BoardBatch

PIECE_TO_TOKEN = {
    None: 0,
    "P": 1,
    "N": 2,
    "B": 3,
    "R": 4,
    "Q": 5,
    "K": 6,
    "p": 7,
    "n": 8,
    "b": 9,
    "r": 10,
    "q": 11,
    "k": 12,
}

MASK_TOKEN = 13


def _encode_square_tokens(board: chess.Board) -> np.ndarray:
    tokens = [
        PIECE_TO_TOKEN[board.piece_at(square).symbol() if board.piece_at(square) else None]
        for square in chess.SQUARES
    ]
    return np.asarray(tokens, dtype=np.int64)


def _encode_global_features(board: chess.Board) -> np.ndarray:
    ep_file_features = np.zeros(8, dtype=np.float32)
    if board.ep_square is not None:
        ep_file_features[chess.square_file(board.ep_square)] = 1.0
    return np.asarray(
        [
            float(board.turn),
            float(board.has_kingside_castling_rights(chess.WHITE)),
            float(board.has_queenside_castling_rights(chess.WHITE)),
            float(board.has_kingside_castling_rights(chess.BLACK)),
            float(board.has_queenside_castling_rights(chess.BLACK)),
            board.halfmove_clock / 100.0,
            board.fullmove_number / 200.0,
            *ep_file_features.tolist(),
        ],
        dtype=np.float32,
    )


def encode_fens(fens: list[str]) -> BoardBatch:
    boards = [chess.Board(fen) for fen in fens]
    square_tokens = np.stack([_encode_square_tokens(board) for board in boards], axis=0)
    global_features = np.stack([_encode_global_features(board) for board in boards], axis=0)
    masks = np.stack([legal_move_mask(board) for board in boards], axis=0)
    return BoardBatch(
        square_tokens=torch.from_numpy(square_tokens),
        global_features=torch.from_numpy(global_features),
        legal_move_mask=torch.from_numpy(masks),
    )
