import hashlib
from pathlib import Path

import chess

import pytest

from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.data.search_trace import SearchBranch, SearchTraceRecord, load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_search_trace_batch_builds_branch_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    assert batch.branch_move_targets.shape[:2] == (2, 2)
    assert batch.branch_hazard_targets.shape == (2, 2)
    assert int(batch.branch_move_targets[0, 0].argmax().item()) == move_to_index("c7c5")
    assert int(batch.branch_move_targets[1, 1].argmax().item()) == move_to_index("g2g4")
    assert float(batch.branch_hazard_targets[1, 1]) == pytest.approx(0.55)


def _expected_continuation_bucket(
    fen: str,
    move: str,
    reply_move: str,
    num_buckets: int,
) -> int:
    board = chess.Board(fen)
    board.push(chess.Move.from_uci(move))
    board.push(chess.Move.from_uci(reply_move))
    ep_square = chess.square_name(board.ep_square) if board.ep_square is not None else "-"
    state_key = " ".join((board.board_fen(), "w" if board.turn else "b", board.castling_xfen(), ep_square))
    digest = hashlib.blake2b(state_key.encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % num_buckets


def test_search_trace_batch_derives_branch_continuation_targets_and_diversity() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))
    num_buckets = 64

    batch = build_search_trace_batch(
        records,
        num_recurrent_steps=3,
        branch_continuation_buckets=num_buckets,
    )

    expected_codes = [
        [
            _expected_continuation_bucket(record.fen, branch.move, branch.reply_move, num_buckets)
            for branch in record.branches[:2]
        ]
        for record in records
    ]
    expected_diversity = [
        [
            sum(code != other for other_idx, other in enumerate(row) if other_idx != idx) / max(1, len(row) - 1)
            for idx, code in enumerate(row)
        ]
        for row in expected_codes
    ]

    assert batch.branch_continuation_targets.shape == (2, 2)
    assert batch.branch_diversity_targets.shape == (2, 2)
    assert batch.branch_continuation_targets.tolist() == expected_codes
    for actual_row, expected_row in zip(batch.branch_diversity_targets.tolist(), expected_diversity):
        assert actual_row == pytest.approx(expected_row)


def test_search_trace_batch_rejects_illegal_branch_moves() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))
    invalid_first = SearchTraceRecord(
        fen=records[0].fen,
        snapshots=records[0].snapshots,
        branches=(
            SearchBranch(move="a1a8", reply_move="g1f3", wdl=(0.36, 0.33, 0.31), hazard=0.10),
            records[0].branches[1],
        ),
        wdl=records[0].wdl,
        mate_distance=records[0].mate_distance,
        conversion=records[0].conversion,
        move_quality=records[0].move_quality,
        collapse=records[0].collapse,
    )

    with pytest.raises(ValueError, match="illegal for trace position"):
        build_search_trace_batch([invalid_first, records[1]], num_recurrent_steps=3)
