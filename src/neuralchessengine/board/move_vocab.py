import chess
import numpy as np

PROMOTIONS = ("q", "r", "b", "n")


def _build_vocab() -> tuple[str, ...]:
    moves: set[str] = set()
    for from_sq in chess.SQUARES:
        from_name = chess.square_name(from_sq)
        for to_sq in chess.SQUARES:
            if from_sq == to_sq:
                continue
            to_name = chess.square_name(to_sq)
            moves.add(f"{from_name}{to_name}")
            if chess.square_rank(from_sq) in (1, 6) and chess.square_rank(to_sq) in (0, 7):
                for promo in PROMOTIONS:
                    moves.add(f"{from_name}{to_name}{promo}")
    return tuple(sorted(moves))


MOVE_VOCAB = _build_vocab()
MOVE_TO_INDEX = {uci: idx for idx, uci in enumerate(MOVE_VOCAB)}


def move_to_index(uci: str) -> int:
    return MOVE_TO_INDEX[uci]


def index_to_move(index: int) -> str:
    return MOVE_VOCAB[index]


def legal_move_mask(board: chess.Board) -> np.ndarray:
    mask = np.zeros(len(MOVE_VOCAB), dtype=np.bool_)
    for move in board.legal_moves:
        mask[MOVE_TO_INDEX[move.uci()]] = True
    return mask
