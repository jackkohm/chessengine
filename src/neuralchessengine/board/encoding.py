import chess
import numpy as np
import torch

from neuralchessengine.board.history import HistoricalPosition
from neuralchessengine.board.move_vocab import legal_move_mask, move_to_index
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
HISTORY_PAD_TOKEN = 0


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


def encode_fens(fens: list[str], history_len: int = 8) -> BoardBatch:
    boards = [chess.Board(fen) for fen in fens]
    square_tokens = np.stack([_encode_square_tokens(board) for board in boards], axis=0)
    global_features = np.stack([_encode_global_features(board) for board in boards], axis=0)
    masks = np.stack([legal_move_mask(board) for board in boards], axis=0)
    batch_size = len(fens)
    return BoardBatch(
        square_tokens=torch.from_numpy(square_tokens),
        global_features=torch.from_numpy(global_features),
        legal_move_mask=torch.from_numpy(masks),
        history_tokens=torch.full((batch_size, history_len), HISTORY_PAD_TOKEN, dtype=torch.long),
        history_mask=torch.zeros((batch_size, history_len), dtype=torch.bool),
        history_irreversible=torch.zeros((batch_size, history_len), dtype=torch.bool),
    )


def encode_history_positions(positions: list[HistoricalPosition], history_len: int = 8) -> BoardBatch:
    if history_len <= 0:
        raise ValueError("encode_history_positions requires history_len >= 1")
    if not positions:
        raise ValueError("encode_history_positions requires at least one position")

    encoded = encode_fens([position.fen for position in positions], history_len=history_len)
    history_tokens = encoded.history_tokens.clone()
    history_mask = encoded.history_mask.clone()
    history_irreversible = encoded.history_irreversible.clone()

    for row_idx, position in enumerate(positions):
        if len(position.recent_moves) != len(position.recent_irreversible):
            raise ValueError("encode_history_positions requires move and irreversible histories to align")
        if len(position.recent_moves) > history_len:
            raise ValueError("encode_history_positions received more moves than history_len")

        start_idx = history_len - len(position.recent_moves)
        for offset, (uci, is_irreversible) in enumerate(
            zip(position.recent_moves, position.recent_irreversible, strict=True),
            start=start_idx,
        ):
            history_tokens[row_idx, offset] = move_to_index(uci) + 1
            history_mask[row_idx, offset] = True
            history_irreversible[row_idx, offset] = is_irreversible

    return BoardBatch(
        square_tokens=encoded.square_tokens,
        global_features=encoded.global_features,
        legal_move_mask=encoded.legal_move_mask,
        history_tokens=history_tokens,
        history_mask=history_mask,
        history_irreversible=history_irreversible,
    )
