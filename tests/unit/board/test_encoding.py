import chess
import pytest

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import move_to_index


def _square_index(file_idx: int, rank_idx: int) -> int:
    return chess.square(file_idx, rank_idx)


def test_encode_fens_returns_square_tokens_globals_and_legal_mask() -> None:
    batch = encode_fens([chess.STARTING_FEN, "4k3/8/8/8/8/8/4K3/8 w - - 0 1"])

    assert batch.square_tokens.shape == (2, 64)
    assert batch.global_features.shape == (2, 15)
    assert batch.legal_move_mask.shape[0] == 2
    assert bool(batch.legal_move_mask[0, move_to_index("e2e4")])


def test_encode_fens_emits_explicit_empty_history() -> None:
    batch = encode_fens([chess.STARTING_FEN])

    assert batch.history_tokens.shape == (1, 8)
    assert batch.history_mask.shape == (1, 8)
    assert batch.history_irreversible.shape == (1, 8)
    assert not batch.history_mask.any()


def test_encode_fens_starting_position_tokens_and_globals_match_fen() -> None:
    batch = encode_fens([chess.STARTING_FEN])
    tokens = batch.square_tokens[0]

    e1 = _square_index(4, 0)
    e8 = _square_index(4, 7)
    assert tokens[e1].item() == 6  # K
    assert tokens[e8].item() == 12  # k
    assert tokens[0].item() == 4  # a1 rook (R)

    g = batch.global_features[0]
    assert g[0].item() == pytest.approx(1.0)  # white to move
    assert g[1].item() == pytest.approx(1.0)  # W O-O
    assert g[2].item() == pytest.approx(1.0)  # W O-O-O
    assert g[3].item() == pytest.approx(1.0)  # B O-O
    assert g[4].item() == pytest.approx(1.0)  # B O-O-O
    assert g[5].item() == pytest.approx(0.0)  # halfmove / 100
    assert g[6].item() == pytest.approx(1.0 / 200.0)  # fullmove / 200
    assert g[7:].tolist() == pytest.approx([0.0] * 8)  # no en-passant square in FEN


def test_legal_move_mask_excludes_illegal_move() -> None:
    batch = encode_fens([chess.STARTING_FEN])
    assert not bool(batch.legal_move_mask[0, move_to_index("e2e5")])


def test_legal_move_mask_includes_promotion_when_applicable() -> None:
    batch = encode_fens(["2k5/4P3/8/8/8/8/8/4K3 w - - 0 1"])
    assert bool(batch.legal_move_mask[0, move_to_index("e7e8q")])


def test_en_passant_global_feature_set_when_fen_has_ep_square() -> None:
    board = chess.Board()
    for uci in ("e2e4", "a7a6", "e4e5", "d7d5"):
        board.push_uci(uci)
    assert board.ep_square is not None
    batch = encode_fens([board.fen()])
    assert batch.global_features[0, 7:].tolist() == pytest.approx([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])


def test_ep_file_encoding_disambiguates_en_passant_targets() -> None:
    c_file = "4k3/8/8/8/2PpP3/8/8/4K3 b - c3 0 1"
    e_file = "4k3/8/8/8/2PpP3/8/8/4K3 b - e3 0 1"

    batch = encode_fens([c_file, e_file])

    assert batch.global_features[0].tolist() != batch.global_features[1].tolist()
    assert bool(batch.legal_move_mask[0, move_to_index("d4c3")])
    assert not bool(batch.legal_move_mask[0, move_to_index("d4e3")])
    assert bool(batch.legal_move_mask[1, move_to_index("d4e3")])
    assert not bool(batch.legal_move_mask[1, move_to_index("d4c3")])
