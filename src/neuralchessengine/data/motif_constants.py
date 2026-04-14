"""Lightweight tactical motif constants shared across config and data paths."""

from __future__ import annotations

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
