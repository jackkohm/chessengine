from dataclasses import dataclass

import torch

from neuralchessengine.board.encoding import encode_history_positions
from neuralchessengine.board.history import GameHistory, replay_game_history
from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.board.state import BoardBatch


@dataclass(frozen=True)
class NextMovePretrainBatch:
    board: BoardBatch
    next_move_targets: torch.Tensor

    def to(self, device: torch.device) -> "NextMovePretrainBatch":
        return NextMovePretrainBatch(
            board=self.board.to(device),
            next_move_targets=self.next_move_targets.to(device),
        )


def build_next_move_pretrain_batch(
    games: list[GameHistory],
    history_len: int = 8,
) -> NextMovePretrainBatch:
    if not games:
        raise ValueError("build_next_move_pretrain_batch requires at least one game")

    positions = []
    targets: list[int] = []
    for game in games:
        if not game.moves:
            raise ValueError("build_next_move_pretrain_batch requires at least one move per game")
        replayed = replay_game_history(game, history_len=history_len)
        if len(replayed) - 1 != len(game.moves):
            raise ValueError(
                "build_next_move_pretrain_batch requires replayed positions to align with next-move targets"
            )
        positions.extend(replayed[:-1])
        targets.extend(move_to_index(uci) for uci in game.moves)

    return NextMovePretrainBatch(
        board=encode_history_positions(positions, history_len=history_len),
        next_move_targets=torch.tensor(targets, dtype=torch.long),
    )
