import chess

from neuralchessengine.board.encoding import encode_history_positions
from neuralchessengine.board.history import GameHistory, replay_game_history


def test_replay_game_history_tracks_recent_moves_and_irreversible_flags() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1", "f6g8", "g1f3"),
    )

    positions = replay_game_history(game, history_len=4)

    assert positions[0].fen == chess.STARTING_FEN
    assert positions[0].recent_moves == ()
    assert positions[-1].recent_moves == ("g8f6", "f3g1", "f6g8", "g1f3")
    assert positions[-1].recent_irreversible == (False, False, False, False)


def test_replay_game_history_marks_irreversible_moves_true() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "g8f6", "e4e5", "d7d5"),
    )

    positions = replay_game_history(game, history_len=4)

    assert positions[1].recent_irreversible == (True,)
    assert positions[-1].recent_irreversible == (True, False, True, True)


def test_encode_history_positions_pads_left_and_marks_valid_slots() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1"),
    )
    positions = replay_game_history(game, history_len=4)

    batch = encode_history_positions([positions[-1]], history_len=4)

    assert batch.history_mask[0].tolist() == [False, True, True, True]
    assert int(batch.history_tokens[0, -1].item()) > 0
