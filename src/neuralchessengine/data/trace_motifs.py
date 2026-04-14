"""Bounded tactical motif vocabulary for joining Lichess puzzle themes onto search traces.

The multi-hot dimension order is **alphabetical** by slot name (``TACTICAL_MOTIF_LABELS``).
Raw theme tokens from ``PuzzleCorpusRecord.themes`` are normalized (lowercase, strip) and
mapped through :data:`RAW_THEME_ALIASES` onto those slots. Tokens with no mapping are
ignored (no bit set), keeping the encoding deterministic and bounded.

This module is intentionally **torch-free**; batch builders convert multi-hot tuples to tensors.
"""

from __future__ import annotations

from pathlib import Path

import chess

from neuralchessengine.data.puzzle_corpus import PuzzleCorpusRecord, load_puzzle_corpus

# Alphabetical canonical slots (fixed size; do not reorder without migrating saved tensors).
TACTICAL_MOTIF_LABELS: tuple[str, ...] = (
    "advantage",
    "deflection",
    "discovered_attack",
    "fork",
    "mate",
    "pin",
    "promotion",
    "sacrifice",
    "skewer",
    "trapped",
)

TACTICAL_MOTIF_DIM: int = len(TACTICAL_MOTIF_LABELS)

_LABEL_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(TACTICAL_MOTIF_LABELS)}

# Normalized keys: lowercase alnum only (e.g. mateIn2 -> matein2).
_RAW_THEME_ALIASES: dict[str, str] = {
    "advantage": "advantage",
    "deflection": "deflection",
    "distraction": "deflection",
    "discoveredattack": "discovered_attack",
    "discoveredcheck": "discovered_attack",
    "fork": "fork",
    "doublecheck": "fork",
    "mate": "mate",
    "matein1": "mate",
    "matein2": "mate",
    "matein3": "mate",
    "matein4": "mate",
    "matein5": "mate",
    "backrankmate": "mate",
    "smotheredmate": "mate",
    "pin": "pin",
    "absolutepin": "pin",
    "relativepin": "pin",
    "promotion": "promotion",
    "advancedpawn": "promotion",
    "removaldefence": "sacrifice",
    "removaldefense": "sacrifice",
    "sacrifice": "sacrifice",
    "capturingdefender": "sacrifice",
    "skewer": "skewer",
    "trappedpiece": "trapped",
    "hangingpiece": "trapped",
}


def _normalize_theme_key(raw: str) -> str:
    return "".join(ch for ch in raw.lower() if ch.isalnum())


def _canonical_slot_for_theme(raw: str) -> str | None:
    key = _normalize_theme_key(raw)
    if not key:
        return None
    return _RAW_THEME_ALIASES.get(key)


def encode_puzzle_themes_to_multi_hot(themes: tuple[str, ...]) -> tuple[float, ...]:
    """Map puzzle theme strings to a fixed-size multi-hot (0.0/1.0 per slot)."""
    out = [0.0] * TACTICAL_MOTIF_DIM
    for raw in themes:
        slot = _canonical_slot_for_theme(raw)
        if slot is None:
            continue
        idx = _LABEL_TO_INDEX.get(slot)
        if idx is None:
            continue
        out[idx] = 1.0
    return tuple(out)


def puzzle_join_key(fen: str) -> str:
    """Normalized FEN key for joining traces to puzzle rows (matches corpus ``Board(fen).fen()``)."""
    return chess.Board(fen).fen()


def build_puzzle_theme_join_index(path: Path) -> dict[str, tuple[str, ...]]:
    """Map ``puzzle_join_key(start_fen)`` to sorted unique raw theme tokens from all matching puzzles."""
    result = load_puzzle_corpus(path)
    buckets: dict[str, list[str]] = {}
    for puzzle in result.puzzles:
        key = puzzle_join_key(puzzle.start_fen)
        buckets.setdefault(key, []).extend(puzzle.themes)
    return {key: tuple(sorted(set(tokens))) for key, tokens in buckets.items()}


def build_puzzle_theme_join_index_from_records(records: tuple[PuzzleCorpusRecord, ...]) -> dict[str, tuple[str, ...]]:
    """Same as :func:`build_puzzle_theme_join_index` but from an in-memory load result."""
    buckets: dict[str, list[str]] = {}
    for puzzle in records:
        key = puzzle_join_key(puzzle.start_fen)
        buckets.setdefault(key, []).extend(puzzle.themes)
    return {key: tuple(sorted(set(tokens))) for key, tokens in buckets.items()}
