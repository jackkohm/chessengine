"""Position-bucket curriculum taxonomy and torch-free stratified sampling helpers.

Buckets are coarse labels for curriculum mixing (opening / middlegame / endgame,
tactical puzzles, policy-trap lines, and drawish / repetition-heavy search traces).
Assignment rules are deterministic and documented; they are heuristics, not game-theoretic phase labels.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from enum import Enum
import random

import chess

from neuralchessengine.data.endgame_corpus import EndgameCorpusRecord
from neuralchessengine.data.policy_trap_corpus import PolicyTrapRecord
from neuralchessengine.data.puzzle_corpus import PuzzleCorpusRecord
from neuralchessengine.data.search_trace import SearchTraceRecord

# Backwards-compatible name for corpus rows (there is no separate PolicyTrapCorpusRecord type).
PolicyTrapCorpusRecord = PolicyTrapRecord

DRAWISH_WDL_THRESHOLD: float = 0.5
_ENDGAME_MAX_PIECES: int = 12
_OPENING_MAX_FULLMOVE: int = 10


class CurriculumBucket(str, Enum):
    OPENING = "opening"
    MIDDLEGAME = "middlegame"
    ENDGAME = "endgame"
    TACTICAL = "tactical"
    POLICY_TRAP = "policy_trap"
    DRAWISH_REPETITION = "drawish_repetition"


def phase_bucket_from_board(board: chess.Board) -> CurriculumBucket:
    """Classify a position into opening / middlegame / endgame using material and move counters."""
    piece_count = len(board.piece_map())
    if piece_count <= _ENDGAME_MAX_PIECES:
        return CurriculumBucket.ENDGAME
    if board.fullmove_number <= _OPENING_MAX_FULLMOVE:
        return CurriculumBucket.OPENING
    return CurriculumBucket.MIDDLEGAME


def bucket_for_fen(fen: str) -> CurriculumBucket:
    """Phase bucket from a FEN string (same rules as :func:`phase_bucket_from_board`)."""
    return phase_bucket_from_board(chess.Board(fen))


def bucket_for_puzzle(record: PuzzleCorpusRecord) -> CurriculumBucket:
    """Lichess-style puzzles are treated as the tactical curriculum slice."""
    return CurriculumBucket.TACTICAL


def bucket_for_endgame_corpus(record: EndgameCorpusRecord) -> CurriculumBucket:
    """Tablebase / endgame corpus rows are always labeled endgame."""
    return CurriculumBucket.ENDGAME


def bucket_for_policy_trap(record: PolicyTrapRecord | PolicyTrapCorpusRecord) -> CurriculumBucket:
    """Policy-trap training pairs live in their own bucket."""
    return CurriculumBucket.POLICY_TRAP


def bucket_for_search_trace(record: SearchTraceRecord) -> CurriculumBucket:
    """Search-trace rows: draw-heavy WDL mass overrides FEN phase (repetition / dead-draw curriculum)."""
    w_win, w_draw, w_loss = record.wdl
    if w_draw >= DRAWISH_WDL_THRESHOLD and w_draw >= w_win and w_draw >= w_loss:
        return CurriculumBucket.DRAWISH_REPETITION
    return phase_bucket_from_board(chess.Board(record.fen))


def normalize_bucket_weights(weights: Mapping[CurriculumBucket, float]) -> dict[CurriculumBucket, float]:
    """Return a full dict over :class:`CurriculumBucket` with missing keys set to 0.0."""
    return {b: float(weights.get(b, 0.0)) for b in CurriculumBucket}


def sample_stratified_index(
    bucket_per_index: Sequence[CurriculumBucket],
    weights: Mapping[CurriculumBucket, float],
    rng: random.Random,
) -> int:
    """Sample an index ``i`` with probability proportional to ``weights[bucket_per_index[i]]``."""
    if not bucket_per_index:
        raise ValueError("bucket_per_index must be non-empty")
    wmap = normalize_bucket_weights(weights)
    wts = [wmap[b] for b in bucket_per_index]
    total = sum(wts)
    if total <= 0.0:
        raise ValueError("no positive stratified weight for any index")
    return rng.choices(range(len(bucket_per_index)), weights=wts, k=1)[0]


def iter_stratified_schedule(
    bucket_per_index: Sequence[CurriculumBucket],
    weights: Mapping[CurriculumBucket, float],
    length: int,
    *,
    rng: random.Random,
) -> Iterator[int]:
    """Yield ``length`` indices sampled with replacement using per-index bucket weights."""
    for _ in range(length):
        yield sample_stratified_index(bucket_per_index, weights, rng)
