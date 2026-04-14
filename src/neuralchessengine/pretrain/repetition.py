from dataclasses import dataclass

import chess
import torch

from neuralchessengine.board.history import GameHistory, replay_game_history
from neuralchessengine.board.encoding import encode_history_positions
from neuralchessengine.board.state import BoardBatch


@dataclass(frozen=True)
class RepetitionPretrainBatch:
    board: BoardBatch
    repetition_targets: torch.Tensor

    def to(self, device: torch.device) -> "RepetitionPretrainBatch":
        return RepetitionPretrainBatch(
            board=self.board.to(device),
            repetition_targets=self.repetition_targets.to(device),
        )


def repetition_target_from_board(board: chess.Board) -> int:
    if board.is_repetition(3):
        return 2
    if board.is_repetition(2):
        return 1
    return 0


def build_repetition_pretrain_batch(
    games: list[GameHistory],
    history_len: int = 8,
) -> RepetitionPretrainBatch:
    if not games:
        raise ValueError("build_repetition_pretrain_batch requires at least one game")

    positions = []
    targets: list[int] = []
    for game in games:
        replayed = replay_game_history(game, history_len=history_len)
        board = chess.Board(game.start_fen)
        positions.append(replayed[0])
        targets.append(repetition_target_from_board(board))
        for uci, position in zip(game.moves, replayed[1:], strict=True):
            board.push_uci(uci)
            positions.append(position)
            targets.append(repetition_target_from_board(board))

    return RepetitionPretrainBatch(
        board=encode_history_positions(positions, history_len=history_len),
        repetition_targets=torch.tensor(targets, dtype=torch.long),
    )
