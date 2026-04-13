import chess
import torch
from pathlib import Path

from neuralchessengine.board.move_vocab import MOVE_VOCAB, move_to_index
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.search.micro_planner import (
    expand_micro_plan_children,
    run_micro_planner,
    select_branch_moves,
)


def test_select_branch_moves_chooses_distinct_legal_moves_and_expands_children() -> None:
    fens = [
        chess.STARTING_FEN,
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    ]
    branch_move_logits = torch.full((2, 2, len(MOVE_VOCAB)), float("-inf"))
    branch_move_logits[0, 0, move_to_index("e2e4")] = 5.0
    branch_move_logits[0, 1, move_to_index("e2e4")] = 4.0
    branch_move_logits[0, 1, move_to_index("d2d4")] = 3.5
    branch_move_logits[1, 0, move_to_index("g2g3")] = 4.0
    branch_move_logits[1, 1, move_to_index("f2f3")] = 3.0

    selected_moves = select_branch_moves(fens, branch_move_logits)
    child_fens = expand_micro_plan_children(fens, selected_moves)

    assert selected_moves == (("e2e4", "d2d4"), ("g2g3", "f2f3"))
    assert chess.Board(child_fens[0][0]).piece_at(chess.E4).symbol() == "P"
    assert chess.Board(child_fens[1][0]).piece_at(chess.G3).symbol() == "P"


def test_run_micro_planner_returns_legal_child_feedback_shapes() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))
    fens = [record.fen for record in records]
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3, num_branches=2))

    result = run_micro_planner(model, fens)

    assert len(result.selected_moves) == 2
    assert result.child_wdl_logits.shape == (2, 2, 3)
    assert result.child_uncertainty.shape == (2, 2)
    for fen, row_moves in zip(fens, result.selected_moves):
        legal_moves = {move.uci() for move in chess.Board(fen).legal_moves}
        assert set(row_moves).issubset(legal_moves)
