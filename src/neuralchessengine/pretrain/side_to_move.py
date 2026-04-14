from dataclasses import dataclass

import chess
import torch

from neuralchessengine.board.encoding import encode_history_positions
from neuralchessengine.board.history import GameHistory, replay_game_history
from neuralchessengine.board.state import BoardBatch


@dataclass(frozen=True)
class SideToMovePretrainBatch:
    board: BoardBatch
    next_in_check_targets: torch.Tensor
    next_irreversible_targets: torch.Tensor
    next_legal_count_bucket_targets: torch.Tensor

    def to(self, device: torch.device) -> "SideToMovePretrainBatch":
        return SideToMovePretrainBatch(
            board=self.board.to(device),
            next_in_check_targets=self.next_in_check_targets.to(device),
            next_irreversible_targets=self.next_irreversible_targets.to(device),
            next_legal_count_bucket_targets=self.next_legal_count_bucket_targets.to(device),
        )


def build_side_to_move_pretrain_batch(
    games: list[GameHistory],
    history_len: int = 8,
) -> SideToMovePretrainBatch:
    if not games:
        raise ValueError("build_side_to_move_pretrain_batch requires at least one game")

    positions = []
    next_in_check_targets: list[int] = []
    next_irreversible_targets: list[int] = []
    next_legal_count_bucket_targets: list[int] = []
    for game in games:
        if not game.moves:
            raise ValueError("build_side_to_move_pretrain_batch requires at least one move per game")
        replayed = replay_game_history(game, history_len=history_len)
        if len(replayed) - 1 != len(game.moves):
            raise ValueError(
                "build_side_to_move_pretrain_batch requires replayed positions to align with consequence targets"
            )
        positions.extend(replayed[:-1])
        board = chess.Board(game.start_fen)
        for uci in game.moves:
            move = chess.Move.from_uci(uci)
            next_irreversible_targets.append(int(board.is_irreversible(move)))
            board.push(move)
            next_in_check_targets.append(int(board.is_check()))
            next_legal_count_bucket_targets.append(min(board.legal_moves.count(), 7))

    return SideToMovePretrainBatch(
        board=encode_history_positions(positions, history_len=history_len),
        next_in_check_targets=torch.tensor(next_in_check_targets, dtype=torch.long),
        next_irreversible_targets=torch.tensor(next_irreversible_targets, dtype=torch.long),
        next_legal_count_bucket_targets=torch.tensor(next_legal_count_bucket_targets, dtype=torch.long),
    )
