import chess
import torch

from neuralchessengine.board.encoding import encode_fens, encode_history_positions
from neuralchessengine.board.history import GameHistory, replay_game_history
from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.board.state import BoardBatch
from neuralchessengine.config import ModelConfig
from neuralchessengine.model.embeddings import SquareTokenEmbedder
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_square_token_embedder_appends_history_tokens() -> None:
    game = GameHistory(start_fen=chess.STARTING_FEN, moves=("g1f3", "g8f6", "f3g1"))
    positions = replay_game_history(game, history_len=8)
    board = encode_history_positions(positions[1:], history_len=8)
    model = SquareTokenEmbedder(ModelConfig())

    tokens = model(board)

    assert tokens.shape == (len(positions) - 1, ModelConfig().seq_len, ModelConfig().d_model)


def test_square_token_embedder_uses_history_for_repeated_position() -> None:
    base = encode_fens([chess.STARTING_FEN, chess.STARTING_FEN])
    board = BoardBatch(
        square_tokens=base.square_tokens,
        global_features=base.global_features,
        legal_move_mask=base.legal_move_mask,
        history_tokens=torch.tensor(
            [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, move_to_index("g1f3") + 1],
            ],
            dtype=torch.long,
        ),
        history_mask=torch.tensor(
            [
                [False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, True],
            ],
            dtype=torch.bool,
        ),
        history_irreversible=torch.zeros((2, 8), dtype=torch.bool),
    )
    model = SquareTokenEmbedder(ModelConfig())

    tokens = model(board)

    assert not torch.allclose(tokens[0], tokens[1])


def test_recurrent_planner_accepts_history_aware_board_batches() -> None:
    game = GameHistory(start_fen=chess.STARTING_FEN, moves=("g1f3", "g8f6", "f3g1"))
    positions = replay_game_history(game, history_len=8)
    board = encode_history_positions(positions[1:], history_len=8)
    model = RecurrentPlanner(ModelConfig())

    outputs = model(board)

    assert outputs.policy_logits.shape[0] == len(positions) - 1
