"""Model-backed move selection: legal masked policy argmax."""

import chess
import pytest
import torch

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import MOVE_VOCAB, index_to_move, move_to_index
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.motif_constants import TACTICAL_MOTIF_DIM
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.engine_move_selector import (
    ModelMoveSelector,
    run_single_position_inference,
    uci_from_masked_policy_argmax,
)


def _fake_inference_result(policy_logits: torch.Tensor):
    from neuralchessengine.model.recurrent import RecurrentOutputs

    return type(
        "R",
        (),
        {
            "outputs": RecurrentOutputs(
                policy_logits=policy_logits,
                rank_stability_logits=torch.zeros(1, len(MOVE_VOCAB)),
                improvement_logits=torch.zeros(1, len(MOVE_VOCAB)),
                branch_move_logits=torch.zeros(1, 2, len(MOVE_VOCAB)),
                branch_reply_logits=torch.zeros(1, 2, len(MOVE_VOCAB)),
                branch_hazard_logits=torch.zeros(1, 2),
                branch_continuation_logits=torch.zeros(1, 2, 64),
                branch_wdl_logits=torch.zeros(1, 2, 3),
                branch_diversity=torch.zeros(1, 2),
                branch_uncertainty=torch.zeros(1, 2),
                wdl_logits=torch.zeros(1, 3),
                mate_distance_logits=torch.zeros(1, 6),
                conversion_logits=torch.zeros(1, 4),
                move_quality_logits=torch.zeros(1, 8),
                collapse_logits=torch.zeros(1, 4),
                uncertainty=torch.zeros(1, 1),
                halting_logits=torch.zeros(1, 2),
                halting_benefit_logits=torch.zeros(1, 2),
                move_criticality_logits=torch.zeros(1, 1),
                motif_logits=torch.zeros((1, TACTICAL_MOTIF_DIM)),
                step_policy_logits=torch.zeros(1, 1, len(MOVE_VOCAB)),
                step_rank_stability_logits=torch.zeros(1, 1, len(MOVE_VOCAB)),
                step_improvement_logits=torch.zeros(1, 1, len(MOVE_VOCAB)),
                step_halting_logits=torch.zeros(1, 1, 2),
                step_halting_benefit_logits=torch.zeros(1, 1, 2),
                step_motif_logits=torch.zeros((1, 1, TACTICAL_MOTIF_DIM)),
            )
        },
    )()


def test_uci_from_masked_policy_argmax_picks_highest_legal() -> None:
    logits = torch.full((len(MOVE_VOCAB),), -1e9)
    target = move_to_index("e2e4")
    logits[target] = 10.0
    mask = torch.zeros(len(MOVE_VOCAB), dtype=torch.bool)
    mask[target] = True
    mask[move_to_index("e2e3")] = True
    logits[move_to_index("e2e3")] = 1.0

    uci = uci_from_masked_policy_argmax(logits, mask)
    assert uci == "e2e4"


def test_uci_from_masked_policy_argmax_requires_legal_move() -> None:
    logits = torch.zeros(len(MOVE_VOCAB))
    mask = torch.zeros(len(MOVE_VOCAB), dtype=torch.bool)
    with pytest.raises(ValueError, match="no legal move"):
        uci_from_masked_policy_argmax(logits, mask)


def test_model_move_selector_returns_legal_move_startpos() -> None:
    torch.manual_seed(0)
    board = chess.Board()
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=4))
    selector = ModelMoveSelector(planner, device=torch.device("cpu"), max_recurrent_steps=3)
    uci = selector.select_move(board)
    move = chess.Move.from_uci(uci)
    assert board.is_legal(move)


def test_model_move_selector_raises_on_terminal_board() -> None:
    # Stalemate: Black to move, no legal moves
    fen = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
    board = chess.Board(fen)
    assert board.is_stalemate()
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=2))
    selector = ModelMoveSelector(planner, device=torch.device("cpu"), max_recurrent_steps=2)
    with pytest.raises(ValueError, match="no legal moves"):
        selector.select_move(board)


def test_model_move_selector_respects_injected_policy_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chosen move follows argmax over (masked) logits from the final inference tensor."""
    board = chess.Board()
    want = "b1c3"
    idx = move_to_index(want)
    fake_logits = torch.full((1, len(MOVE_VOCAB)), -1e9)
    fake_logits[0, idx] = 0.0

    from neuralchessengine.runtime import engine_move_selector as mod

    def fake_infer(_planner, batch, **kwargs):
        return _fake_inference_result(fake_logits)

    monkeypatch.setattr(mod, "run_single_position_inference", fake_infer)
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=2))
    selector = ModelMoveSelector(planner, device=torch.device("cpu"), max_recurrent_steps=2)
    assert selector.select_move(board) == want


def test_run_single_position_inference_research_mode_enforces_refinement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    board = chess.Board()
    batch = encode_fens([board.fen()])
    captured: dict[str, object] = {}
    fake_logits = torch.full((1, len(MOVE_VOCAB)), -1e9)
    fake_logits[0, move_to_index("e2e4")] = 0.0

    from neuralchessengine.runtime import engine_move_selector as mod

    def fake_research(_planner, _board_batch, root_fens, **kwargs):
        captured["root_fens"] = root_fens
        captured["max_recurrent_steps_before_micro"] = kwargs["max_recurrent_steps_before_micro"]
        captured["post_microplan_refinement_steps"] = kwargs["post_microplan_refinement_steps"]
        return _fake_inference_result(fake_logits)

    monkeypatch.setattr(mod, "research_inference_with_microplan", fake_research)
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=2))
    result = run_single_position_inference(
        planner,
        batch,
        max_recurrent_steps=2,
        use_research_microplan=True,
        root_fens=[board.fen()],
        post_microplan_refinement_steps=0,
    )

    assert captured["root_fens"] == [board.fen()]
    assert captured["max_recurrent_steps_before_micro"] == 2
    assert captured["post_microplan_refinement_steps"] == 1
    assert result.outputs.policy_logits.shape == fake_logits.shape


def test_model_move_selector_illegal_high_logit_masked_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """If illegal slots have high raw logits, legality mask still restricts choice."""
    board = chess.Board()
    illegal_idx = None
    for i in range(len(MOVE_VOCAB)):
        uci = index_to_move(i)
        m = chess.Move.from_uci(uci)
        if m not in board.legal_moves:
            illegal_idx = i
            break
    assert illegal_idx is not None

    from neuralchessengine.runtime import engine_move_selector as mod

    def fake_infer(_planner, b, **kwargs):
        fake_logits = torch.full((1, len(MOVE_VOCAB)), -10.0)
        fake_logits[0, illegal_idx] = 100.0
        return _fake_inference_result(fake_logits)

    monkeypatch.setattr(mod, "run_single_position_inference", fake_infer)
    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=2))
    selector = ModelMoveSelector(planner, device=torch.device("cpu"), max_recurrent_steps=2)
    uci = selector.select_move(board)
    assert chess.Move.from_uci(uci) in board.legal_moves
    assert move_to_index(uci) != illegal_idx
