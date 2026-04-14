from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import csv

import chess


_REQUIRED_COLUMNS = (
    "FEN",
    "TrapMove",
    "SafeMove",
    "RefutationMove",
    "Source",
    "Theme",
)


class PolicyTrapRejectionKind(str, Enum):
    MALFORMED_FEN = "malformed_fen"
    MALFORMED_ROW = "malformed_row"
    INVALID_MOVE_UCI = "invalid_move_uci"
    ILLEGAL_TRAP_AT_ROOT = "illegal_trap_at_root"
    ILLEGAL_SAFE_AT_ROOT = "illegal_safe_at_root"
    ILLEGAL_REFUTATION_AFTER_TRAP = "illegal_refutation_after_trap"


@dataclass(frozen=True)
class PolicyTrapRecord:
    root_fen: str
    trap_move_uci: str
    safe_move_uci: str
    refutation_move_uci: str
    source: str
    themes: tuple[str, ...]


@dataclass(frozen=True)
class RejectedPolicyTrapRecord:
    index: int
    kind: PolicyTrapRejectionKind
    reason: str
    source_hint: str | None


@dataclass(frozen=True)
class PolicyTrapCorpusLoadResult:
    records: tuple[PolicyTrapRecord, ...]
    rejected: tuple[RejectedPolicyTrapRecord, ...]


@dataclass(frozen=True)
class PolicyTrapCorpusSummary:
    accepted_records: int
    rejected_records: int
    source_frequencies: dict[str, int]
    theme_frequencies: dict[str, int]
    rejections_by_kind: dict[PolicyTrapRejectionKind, int]


class _PolicyTrapValidationError(Exception):
    def __init__(self, kind: PolicyTrapRejectionKind, reason: str):
        super().__init__(reason)
        self.kind = kind
        self.reason = reason


def load_policy_trap_corpus(path: Path) -> PolicyTrapCorpusLoadResult:
    records: list[PolicyTrapRecord] = []
    rejected: list[RejectedPolicyTrapRecord] = []

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        _validate_required_columns(reader.fieldnames)

        for index, row in enumerate(reader, start=1):
            source_hint = _clean_field(row.get("Source"))
            try:
                records.append(_parse_row(row))
            except _PolicyTrapValidationError as exc:
                rejected.append(
                    RejectedPolicyTrapRecord(
                        index=index,
                        kind=exc.kind,
                        reason=exc.reason,
                        source_hint=source_hint,
                    )
                )

    return PolicyTrapCorpusLoadResult(
        records=tuple(records),
        rejected=tuple(rejected),
    )


def summarize_policy_trap_corpus(result: PolicyTrapCorpusLoadResult) -> PolicyTrapCorpusSummary:
    return PolicyTrapCorpusSummary(
        accepted_records=len(result.records),
        rejected_records=len(result.rejected),
        source_frequencies=dict(Counter(record.source for record in result.records)),
        theme_frequencies=dict(
            Counter(theme for record in result.records for theme in record.themes)
        ),
        rejections_by_kind=dict(Counter(record.kind for record in result.rejected)),
    )


def _parse_row(row: dict[str, str | None]) -> PolicyTrapRecord:
    fen_raw = _clean_field(row.get("FEN"))
    if fen_raw is None:
        raise _PolicyTrapValidationError(
            PolicyTrapRejectionKind.MALFORMED_ROW,
            "root FEN is empty",
        )

    try:
        board = chess.Board(fen_raw)
    except ValueError as exc:
        raise _PolicyTrapValidationError(
            PolicyTrapRejectionKind.MALFORMED_FEN,
            f"malformed FEN: {exc}",
        ) from exc

    root_fen = board.fen()

    trap_token = _require_move_field(row.get("TrapMove"), "trap move")
    safe_token = _require_move_field(row.get("SafeMove"), "safe move")
    refutation_token = _require_move_field(row.get("RefutationMove"), "refutation move")

    trap_move = _parse_uci(trap_token, "trap move")
    safe_move = _parse_uci(safe_token, "safe move")
    refutation_move = _parse_uci(refutation_token, "refutation move")

    if not board.is_legal(trap_move):
        raise _PolicyTrapValidationError(
            PolicyTrapRejectionKind.ILLEGAL_TRAP_AT_ROOT,
            f"illegal trap move {trap_move.uci()} at root position",
        )
    if not board.is_legal(safe_move):
        raise _PolicyTrapValidationError(
            PolicyTrapRejectionKind.ILLEGAL_SAFE_AT_ROOT,
            f"illegal safe move {safe_move.uci()} at root position",
        )

    after_trap = board.copy(stack=False)
    after_trap.push(trap_move)
    if not after_trap.is_legal(refutation_move):
        raise _PolicyTrapValidationError(
            PolicyTrapRejectionKind.ILLEGAL_REFUTATION_AFTER_TRAP,
            f"illegal refutation move {refutation_move.uci()} after trap {trap_move.uci()}",
        )

    source = _normalize_source(row.get("Source"))
    themes = _split_tokens(row.get("Theme"))

    return PolicyTrapRecord(
        root_fen=root_fen,
        trap_move_uci=trap_move.uci(),
        safe_move_uci=safe_move.uci(),
        refutation_move_uci=refutation_move.uci(),
        source=source,
        themes=themes,
    )


def _parse_uci(token: str, label: str) -> chess.Move:
    try:
        return chess.Move.from_uci(token)
    except ValueError as exc:
        raise _PolicyTrapValidationError(
            PolicyTrapRejectionKind.INVALID_MOVE_UCI,
            f"invalid {label} UCI {token!r}",
        ) from exc


def _require_move_field(value: str | None, label: str) -> str:
    cleaned = _clean_field(value)
    if cleaned is None:
        raise _PolicyTrapValidationError(
            PolicyTrapRejectionKind.MALFORMED_ROW,
            f"{label} is empty",
        )
    return cleaned


def _normalize_source(value: str | None) -> str:
    cleaned = _clean_field(value)
    if cleaned is None:
        return "unknown"
    return cleaned


def _validate_required_columns(fieldnames: list[str] | None) -> None:
    if fieldnames is None:
        raise ValueError("policy trap CSV is missing a header row")

    missing = [column for column in _REQUIRED_COLUMNS if column not in fieldnames]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"policy trap CSV is missing required columns: {joined}")


def _clean_field(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if cleaned == "":
        return None
    return cleaned


def _split_tokens(value: str | None) -> tuple[str, ...]:
    cleaned = _clean_field(value)
    if cleaned is None:
        return ()
    return tuple(cleaned.split())
