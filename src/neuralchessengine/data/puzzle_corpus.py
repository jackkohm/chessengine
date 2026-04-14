from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import csv

import chess


_REQUIRED_COLUMNS = (
    "PuzzleId",
    "FEN",
    "Moves",
    "Rating",
    "Themes",
    "GameUrl",
    "OpeningTags",
)


class PuzzleSource(str, Enum):
    LICHESS = "lichess"
    CUSTOM = "custom"
    UNKNOWN = "unknown"

    @classmethod
    def from_value(cls, value: "PuzzleSource | str | None") -> "PuzzleSource":
        if isinstance(value, cls):
            return value
        if value is None:
            return cls.UNKNOWN
        normalized = value.strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        valid_values = ", ".join(member.value for member in cls)
        raise ValueError(f"invalid puzzle source {value!r}; expected one of: {valid_values}")


class PuzzleRejectionKind(str, Enum):
    MALFORMED_FEN = "malformed_fen"
    EMPTY_SOLUTION_LINE = "empty_solution_line"
    ILLEGAL_SOLUTION_SEQUENCE = "illegal_solution_sequence"
    MALFORMED_ROW = "malformed_row"


@dataclass(frozen=True)
class PuzzleCorpusRecord:
    puzzle_id: str
    start_fen: str
    solution_moves: tuple[str, ...]
    rating: int | None
    themes: tuple[str, ...]
    source: PuzzleSource
    game_url: str | None
    opening_tags: tuple[str, ...]


@dataclass(frozen=True)
class RejectedPuzzleRecord:
    index: int
    puzzle_id: str | None
    source: PuzzleSource
    kind: PuzzleRejectionKind
    reason: str


@dataclass(frozen=True)
class PuzzleCorpusLoadResult:
    puzzles: tuple[PuzzleCorpusRecord, ...]
    rejected: tuple[RejectedPuzzleRecord, ...]


@dataclass(frozen=True)
class PuzzleCorpusSummary:
    accepted_puzzles: int
    rejected_puzzles: int
    total_solution_plies: int
    theme_frequencies: dict[str, int]
    puzzles_by_source: dict[PuzzleSource, int]
    rejections_by_kind: dict[PuzzleRejectionKind, int]


class _PuzzleValidationError(Exception):
    def __init__(self, kind: PuzzleRejectionKind, reason: str):
        super().__init__(reason)
        self.kind = kind
        self.reason = reason


def load_puzzle_corpus(path: Path, source: PuzzleSource | str | None = None) -> PuzzleCorpusLoadResult:
    puzzles: list[PuzzleCorpusRecord] = []
    rejected: list[RejectedPuzzleRecord] = []
    resolved_source = _resolve_source(path, source)

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        _validate_required_columns(reader.fieldnames)

        for index, row in enumerate(reader, start=1):
            try:
                puzzles.append(_parse_row(row, resolved_source))
            except _PuzzleValidationError as exc:
                rejected.append(
                    RejectedPuzzleRecord(
                        index=index,
                        puzzle_id=_clean_field(row.get("PuzzleId")),
                        source=resolved_source,
                        kind=exc.kind,
                        reason=exc.reason,
                    )
                )

    return PuzzleCorpusLoadResult(
        puzzles=tuple(puzzles),
        rejected=tuple(rejected),
    )


def summarize_puzzle_corpus(result: PuzzleCorpusLoadResult) -> PuzzleCorpusSummary:
    return PuzzleCorpusSummary(
        accepted_puzzles=len(result.puzzles),
        rejected_puzzles=len(result.rejected),
        total_solution_plies=sum(len(record.solution_moves) for record in result.puzzles),
        theme_frequencies=dict(Counter(theme for record in result.puzzles for theme in record.themes)),
        puzzles_by_source=dict(Counter(record.source for record in result.puzzles)),
        rejections_by_kind=dict(Counter(record.kind for record in result.rejected)),
    )


def _parse_row(row: dict[str, str | None], source: PuzzleSource) -> PuzzleCorpusRecord:
    puzzle_id = _clean_field(row.get("PuzzleId"))
    if puzzle_id is None:
        raise _PuzzleValidationError(
            PuzzleRejectionKind.MALFORMED_ROW,
            "puzzle id is empty",
        )

    fen = _clean_field(row.get("FEN"))
    if fen is None:
        raise _PuzzleValidationError(
            PuzzleRejectionKind.MALFORMED_FEN,
            "starting FEN is empty",
        )

    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise _PuzzleValidationError(
            PuzzleRejectionKind.MALFORMED_FEN,
            f"malformed FEN: {exc}",
        ) from exc

    start_fen = board.fen()
    solution_moves = _parse_solution_moves(row.get("Moves"), board)
    rating = _parse_rating(row.get("Rating"))

    return PuzzleCorpusRecord(
        puzzle_id=puzzle_id,
        start_fen=start_fen,
        solution_moves=solution_moves,
        rating=rating,
        themes=_split_tokens(row.get("Themes")),
        source=source,
        game_url=_clean_field(row.get("GameUrl")),
        opening_tags=_split_tokens(row.get("OpeningTags")),
    )


def _parse_solution_moves(value: str | None, board: chess.Board) -> tuple[str, ...]:
    raw_line = _clean_field(value)
    if raw_line is None:
        raise _PuzzleValidationError(
            PuzzleRejectionKind.EMPTY_SOLUTION_LINE,
            "solution line is empty",
        )

    tokens = tuple(raw_line.split())
    if not tokens:
        raise _PuzzleValidationError(
            PuzzleRejectionKind.EMPTY_SOLUTION_LINE,
            "solution line is empty",
        )

    for token in tokens:
        try:
            move = chess.Move.from_uci(token)
        except ValueError as exc:
            raise _PuzzleValidationError(
                PuzzleRejectionKind.ILLEGAL_SOLUTION_SEQUENCE,
                f"invalid solution move {token}",
            ) from exc
        if not board.is_legal(move):
            raise _PuzzleValidationError(
                PuzzleRejectionKind.ILLEGAL_SOLUTION_SEQUENCE,
                f"illegal solution move {token}",
            )
        board.push(move)

    return tokens


def _resolve_source(path: Path, source: PuzzleSource | str | None) -> PuzzleSource:
    if source is not None:
        return PuzzleSource.from_value(source)

    lowered_path = str(path).lower()
    if "lichess" in lowered_path:
        return PuzzleSource.LICHESS
    if "custom" in lowered_path:
        return PuzzleSource.CUSTOM
    return PuzzleSource.UNKNOWN


def _validate_required_columns(fieldnames: list[str] | None) -> None:
    if fieldnames is None:
        raise ValueError("puzzle CSV is missing a header row")

    missing = [column for column in _REQUIRED_COLUMNS if column not in fieldnames]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"puzzle CSV is missing required columns: {joined}")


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


def _parse_rating(value: str | None) -> int | None:
    cleaned = _clean_field(value)
    if cleaned is None:
        return None
    try:
        return int(cleaned)
    except ValueError as exc:
        raise _PuzzleValidationError(
            PuzzleRejectionKind.MALFORMED_ROW,
            f"invalid rating {cleaned!r}",
        ) from exc
