from dataclasses import dataclass

import chess
import torch

from neuralchessengine.board.encoding import encode_history_positions
from neuralchessengine.board.history import GameHistory, replay_game_history
from neuralchessengine.board.state import BoardBatch


@dataclass(frozen=True)
class DrawabilityPretrainBatch:
    board: BoardBatch
    drawability_targets: torch.Tensor

    def to(self, device: torch.device) -> "DrawabilityPretrainBatch":
        return DrawabilityPretrainBatch(
            board=self.board.to(device),
            drawability_targets=self.drawability_targets.to(device),
        )


def drawability_target_from_board(board: chess.Board) -> int:
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_fivefold_repetition()
        or board.is_seventyfive_moves()
    ):
        return 2
    if board.can_claim_threefold_repetition() or board.can_claim_fifty_moves():
        return 1
    return 0


def build_drawability_pretrain_batch(
    games: list[GameHistory],
    history_len: int = 8,
) -> DrawabilityPretrainBatch:
    if not games:
        raise ValueError("build_drawability_pretrain_batch requires at least one game")

    positions = []
    targets: list[int] = []
    for game in games:
        replayed = replay_game_history(game, history_len=history_len)
        board = chess.Board(game.start_fen)
        positions.append(replayed[0])
        targets.append(drawability_target_from_board(board))
        for uci, position in zip(game.moves, replayed[1:], strict=True):
            board.push_uci(uci)
            positions.append(position)
            targets.append(drawability_target_from_board(board))

    return DrawabilityPretrainBatch(
        board=encode_history_positions(positions, history_len=history_len),
        drawability_targets=torch.tensor(targets, dtype=torch.long),
    )
