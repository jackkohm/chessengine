from pathlib import Path
from dataclasses import dataclass

import chess
import torch

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import index_to_move
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.device import require_cuda


@dataclass(frozen=True)
class MicroPlanResult:
    selected_moves: tuple[tuple[str, ...], ...]
    child_fens: tuple[tuple[str, ...], ...]
    child_wdl_logits: torch.Tensor
    child_uncertainty: torch.Tensor


def select_branch_moves(
    fens: list[str],
    branch_move_logits: torch.Tensor,
) -> tuple[tuple[str, ...], ...]:
    logits_cpu = branch_move_logits.detach().cpu()
    if len(fens) != logits_cpu.shape[0]:
        raise ValueError("fens and branch_move_logits batch size must match")
    selections = []
    for fen, row_logits in zip(fens, logits_cpu):
        board = chess.Board(fen)
        legal_moves = {move.uci() for move in board.legal_moves}
        if len(legal_moves) < row_logits.shape[0]:
            raise ValueError(f"micro planner requires at least {row_logits.shape[0]} distinct legal moves for {fen}")
        used_moves: set[str] = set()
        row_selection = []
        for slot_logits in row_logits:
            candidate_indices = torch.argsort(slot_logits, descending=True)
            chosen_move = None
            for candidate_idx in candidate_indices.tolist():
                move = index_to_move(candidate_idx)
                if move in legal_moves and move not in used_moves:
                    chosen_move = move
                    break
            if chosen_move is None:
                raise ValueError(f"could not decode a distinct legal branch move for {fen}")
            used_moves.add(chosen_move)
            row_selection.append(chosen_move)
        selections.append(tuple(row_selection))
    return tuple(selections)


def expand_micro_plan_children(
    fens: list[str],
    selected_moves: tuple[tuple[str, ...], ...],
) -> tuple[tuple[str, ...], ...]:
    if len(fens) != len(selected_moves):
        raise ValueError("fens and selected_moves must have the same row count")
    child_rows = []
    for fen, row_moves in zip(fens, selected_moves):
        board = chess.Board(fen)
        children = []
        for move_uci in row_moves:
            child = board.copy(stack=False)
            child.push(chess.Move.from_uci(move_uci))
            children.append(child.fen())
        child_rows.append(tuple(children))
    return tuple(child_rows)


def run_micro_planner(
    model,
    fens: list[str],
    num_branches: int | None = None,
) -> MicroPlanResult:
    branch_count = num_branches or model.step.heads.num_branches
    if branch_count < 1:
        raise ValueError("run_micro_planner requires num_branches >= 1")
    if branch_count > model.step.heads.num_branches:
        raise ValueError(
            f"run_micro_planner requested {branch_count} branches, "
            f"but the model only exposes {model.step.heads.num_branches}"
        )
    if not fens:
        raise ValueError("run_micro_planner requires at least one root FEN")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            root_batch = encode_fens(fens).to(device)
            root_outputs = model(root_batch)
            selected_moves = select_branch_moves(fens, root_outputs.branch_move_logits[:, :branch_count, :])
            child_fens = expand_micro_plan_children(fens, selected_moves)
            flat_child_fens = [fen for row in child_fens for fen in row]
            child_batch = encode_fens(flat_child_fens).to(device)
            child_outputs = model(child_batch)
        batch_size = len(fens)
        return MicroPlanResult(
            selected_moves=selected_moves,
            child_fens=child_fens,
            child_wdl_logits=child_outputs.wdl_logits.view(batch_size, branch_count, -1).cpu(),
            child_uncertainty=child_outputs.uncertainty.view(batch_size, branch_count).cpu(),
        )
    finally:
        if was_training:
            model.train()


def run_trace_micro_plan(
    trace_path: str = "tests/fixtures/search_traces/sample_trace.jsonl",
    num_branches: int = 2,
):
    device = require_cuda()
    records = load_search_trace_records(Path(trace_path))
    fens = [record.fen for record in records]
    model = RecurrentPlanner(
        ModelConfig(num_recurrent_steps=len(records[0].snapshots), num_branches=num_branches)
    ).to(device)
    result = run_micro_planner(model, fens, num_branches=num_branches)
    return {
        "num_positions": len(fens),
        "num_branches": num_branches,
        "selected_moves": result.selected_moves,
        "mean_child_uncertainty": float(result.child_uncertainty.mean().item()),
    }
