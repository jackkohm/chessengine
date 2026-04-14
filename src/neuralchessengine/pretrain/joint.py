"""Joint Stage 1 pretraining: board objectives plus optional history-derived heads."""

from __future__ import annotations

from dataclasses import dataclass

import chess
import torch

from neuralchessengine.board.encoding import encode_history_positions
from neuralchessengine.board.history import GameHistory, replay_game_history
from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.pretrain.data import build_pretrain_batch_from_board_batch
from neuralchessengine.pretrain.drawability import drawability_target_from_board
from neuralchessengine.pretrain.losses import (
    board_pretrain_loss_components,
    drawability_cross_entropy_loss,
    next_in_check_cross_entropy_loss,
    next_irreversible_cross_entropy_loss,
    next_legal_count_bucket_cross_entropy_loss,
    next_move_cross_entropy_loss,
    repetition_cross_entropy_loss,
)
from neuralchessengine.pretrain.repetition import repetition_target_from_board
from neuralchessengine.pretrain.schema import PretrainBatch

JOINT_IGNORE_INDEX = -100


@dataclass(frozen=True)
class JointPretrainWeights:
    masked_square: float = 1.0
    legal_move: float = 1.0
    attack_map: float = 1.0
    material_summary: float = 1.0
    king_safety: float = 1.0
    repetition: float = 1.0
    drawability: float = 1.0
    next_move: float = 1.0
    next_in_check: float = 1.0
    next_irreversible: float = 1.0
    next_legal_count_bucket: float = 1.0


@dataclass(frozen=True)
class JointPretrainBatch:
    pretrain: PretrainBatch
    repetition_targets: torch.Tensor | None = None
    drawability_targets: torch.Tensor | None = None
    next_move_targets: torch.Tensor | None = None
    next_in_check_targets: torch.Tensor | None = None
    next_irreversible_targets: torch.Tensor | None = None
    next_legal_count_bucket_targets: torch.Tensor | None = None

    def to(self, device: torch.device) -> JointPretrainBatch:
        return JointPretrainBatch(
            pretrain=self.pretrain.to(device),
            repetition_targets=(
                None if self.repetition_targets is None else self.repetition_targets.to(device)
            ),
            drawability_targets=(
                None if self.drawability_targets is None else self.drawability_targets.to(device)
            ),
            next_move_targets=(
                None if self.next_move_targets is None else self.next_move_targets.to(device)
            ),
            next_in_check_targets=(
                None if self.next_in_check_targets is None else self.next_in_check_targets.to(device)
            ),
            next_irreversible_targets=(
                None if self.next_irreversible_targets is None else self.next_irreversible_targets.to(device)
            ),
            next_legal_count_bucket_targets=(
                None if self.next_legal_count_bucket_targets is None
                else self.next_legal_count_bucket_targets.to(device)
            ),
        )


def joint_pretrain_loss(
    outputs,
    batch: JointPretrainBatch,
    weights: JointPretrainWeights,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    board_comp = board_pretrain_loss_components(outputs, batch.pretrain)
    total = (
        weights.masked_square * board_comp["masked_square"]
        + weights.legal_move * board_comp["legal_move"]
        + weights.attack_map * board_comp["attack_map"]
        + weights.material_summary * board_comp["material_summary"]
        + weights.king_safety * board_comp["king_safety"]
    )
    metrics: dict[str, torch.Tensor] = {
        "loss": total.detach(),
        **{f"{name}_loss": board_comp[name].detach() for name in board_comp},
    }

    if batch.repetition_targets is not None:
        term = repetition_cross_entropy_loss(outputs, batch.repetition_targets)
        total = total + weights.repetition * term
        metrics["repetition_loss"] = term.detach()
    if batch.drawability_targets is not None:
        term = drawability_cross_entropy_loss(outputs, batch.drawability_targets)
        total = total + weights.drawability * term
        metrics["drawability_loss"] = term.detach()
    if batch.next_move_targets is not None:
        term = next_move_cross_entropy_loss(
            outputs,
            batch.next_move_targets,
            ignore_index=JOINT_IGNORE_INDEX,
        )
        total = total + weights.next_move * term
        metrics["next_move_loss"] = term.detach()
    if batch.next_in_check_targets is not None:
        term = next_in_check_cross_entropy_loss(
            outputs,
            batch.next_in_check_targets,
            ignore_index=JOINT_IGNORE_INDEX,
        )
        total = total + weights.next_in_check * term
        metrics["next_in_check_loss"] = term.detach()
    if batch.next_irreversible_targets is not None:
        term = next_irreversible_cross_entropy_loss(
            outputs,
            batch.next_irreversible_targets,
            ignore_index=JOINT_IGNORE_INDEX,
        )
        total = total + weights.next_irreversible * term
        metrics["next_irreversible_loss"] = term.detach()
    if batch.next_legal_count_bucket_targets is not None:
        term = next_legal_count_bucket_cross_entropy_loss(
            outputs,
            batch.next_legal_count_bucket_targets,
            ignore_index=JOINT_IGNORE_INDEX,
        )
        total = total + weights.next_legal_count_bucket * term
        metrics["next_legal_count_bucket_loss"] = term.detach()

    metrics["loss"] = total.detach()
    return total, metrics


def build_joint_pretrain_batch(
    games: list[GameHistory],
    history_len: int = 8,
    mask_probability: float = 0.15,
    seed: int = 0,
) -> JointPretrainBatch:
    if not games:
        raise ValueError("build_joint_pretrain_batch requires at least one game")

    historical_positions = []
    boards_snapshot: list[chess.Board] = []
    repetition_targets: list[int] = []
    drawability_targets: list[int] = []
    next_move_targets: list[int] = []
    next_in_check_targets: list[int] = []
    next_irreversible_targets: list[int] = []
    next_legal_count_bucket_targets: list[int] = []

    for game in games:
        replayed = replay_game_history(game, history_len=history_len)
        board = chess.Board(game.start_fen)
        n_moves = len(game.moves)
        for idx, position in enumerate(replayed):
            historical_positions.append(position)
            boards_snapshot.append(board.copy())
            repetition_targets.append(repetition_target_from_board(board))
            drawability_targets.append(drawability_target_from_board(board))
            if idx < n_moves:
                uci = game.moves[idx]
                move = chess.Move.from_uci(uci)
                next_move_targets.append(move_to_index(uci))
                next_irreversible_targets.append(int(board.is_irreversible(move)))
                board.push(move)
                next_in_check_targets.append(int(board.is_check()))
                next_legal_count_bucket_targets.append(min(board.legal_moves.count(), 7))
            else:
                next_move_targets.append(JOINT_IGNORE_INDEX)
                next_in_check_targets.append(JOINT_IGNORE_INDEX)
                next_irreversible_targets.append(JOINT_IGNORE_INDEX)
                next_legal_count_bucket_targets.append(JOINT_IGNORE_INDEX)

    encoded = encode_history_positions(historical_positions, history_len=history_len)
    pretrain = build_pretrain_batch_from_board_batch(
        encoded,
        boards_snapshot,
        mask_probability=mask_probability,
        seed=seed,
    )
    return JointPretrainBatch(
        pretrain=pretrain,
        repetition_targets=torch.tensor(repetition_targets, dtype=torch.long),
        drawability_targets=torch.tensor(drawability_targets, dtype=torch.long),
        next_move_targets=torch.tensor(next_move_targets, dtype=torch.long),
        next_in_check_targets=torch.tensor(next_in_check_targets, dtype=torch.long),
        next_irreversible_targets=torch.tensor(next_irreversible_targets, dtype=torch.long),
        next_legal_count_bucket_targets=torch.tensor(next_legal_count_bucket_targets, dtype=torch.long),
    )
