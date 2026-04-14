from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import csv

import chess


_REQUIRED_COLUMNS = (
    "FEN",
    "WDL",
    "DTM",
    "DTZ",
    "Source",
)
_MAX_ENDGAME_PIECES = 7


class EndgameWDL(str, Enum):
    WIN = "win"
    DRAW = "draw"
    LOSS = "loss"

    @classmethod
    def from_value(cls, value: "EndgameWDL | str | None") -> "EndgameWDL":
        if isinstance(value, cls):
            return value

        cleaned = _clean_field(value)
        if cleaned is None:
            raise ValueError("invalid WDL label None")

        normalized = cleaned.lower()
        aliases = {
            "w": cls.WIN,
            "win": cls.WIN,
            "d": cls.DRAW,
            "draw": cls.DRAW,
            "l": cls.LOSS,
            "loss": cls.LOSS,
        }
        try:
            return aliases[normalized]
        except KeyError as exc:
            valid_values = ", ".join(("W", "D", "L", "win", "draw", "loss"))
            raise ValueError(
                f"invalid WDL label {cleaned!r}; expected one of: {valid_values}"
            ) from exc


class EndgameRejectionKind(str, Enum):
    MALFORMED_FEN = "malformed_fen"
    TOO_MANY_PIECES = "too_many_pieces"
    INVALID_WDL = "invalid_wdl"
    INVALID_DTM = "invalid_dtm"
    INVALID_DTZ = "invalid_dtz"


@dataclass(frozen=True)
class EndgameCorpusRecord:
    start_fen: str
    wdl: EndgameWDL
    dtm: int | None
    dtz: int | None
    source: str | None
    piece_count: int


@dataclass(frozen=True)
class RejectedEndgameRecord:
    index: int
    fen: str | None
    source: str | None
    kind: EndgameRejectionKind
    reason: str


@dataclass(frozen=True)
class EndgameCorpusLoadResult:
    positions: tuple[EndgameCorpusRecord, ...]
    rejected: tuple[RejectedEndgameRecord, ...]


@dataclass(frozen=True)
class EndgameCorpusSummary:
    accepted_positions: int
    rejected_positions: int
    result_frequencies: dict[EndgameWDL, int]
    piece_count_frequencies: dict[int, int]
    rejections_by_kind: dict[EndgameRejectionKind, int]


class _EndgameValidationError(Exception):
    def __init__(self, kind: EndgameRejectionKind, reason: str):
        super().__init__(reason)
        self.kind = kind
        self.reason = reason


def tablebase_join_key(fen: str) -> str:
    """Stable join key for matching root positions: first four FEN fields (board, side, castling, EP).

    Ignores half-move and fullmove counters so traces and corpus rows can align when only those differ.
    """
    board = chess.Board(fen)
    return " ".join(board.fen().split()[:4])


def build_endgame_tablebase_join_index(path: Path) -> dict[str, EndgameCorpusRecord]:
    """Map `tablebase_join_key(fen)` to corpus rows; first accepted row wins on duplicate keys."""
    result = load_endgame_corpus(path)
    index: dict[str, EndgameCorpusRecord] = {}
    for rec in result.positions:
        key = tablebase_join_key(rec.start_fen)
        if key not in index:
            index[key] = rec
    return index


def load_endgame_corpus(path: Path) -> EndgameCorpusLoadResult:
    positions: list[EndgameCorpusRecord] = []
    rejected: list[RejectedEndgameRecord] = []

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        header_reader = csv.reader(handle)
        fieldnames = next(header_reader, None)
        _validate_required_columns(fieldnames)
        _validate_unique_columns(fieldnames)
        reader = csv.DictReader(handle, fieldnames=fieldnames)

        for index, row in enumerate(reader, start=1):
            try:
                positions.append(_parse_row(row))
            except _EndgameValidationError as exc:
                rejected.append(
                    RejectedEndgameRecord(
                        index=index,
                        fen=_clean_field(row.get("FEN")),
                        source=_clean_field(row.get("Source")),
                        kind=exc.kind,
                        reason=exc.reason,
                    )
                )

    return EndgameCorpusLoadResult(
        positions=tuple(positions),
        rejected=tuple(rejected),
    )


def summarize_endgame_corpus(result: EndgameCorpusLoadResult) -> EndgameCorpusSummary:
    return EndgameCorpusSummary(
        accepted_positions=len(result.positions),
        rejected_positions=len(result.rejected),
        result_frequencies=dict(Counter(record.wdl for record in result.positions)),
        piece_count_frequencies=dict(Counter(record.piece_count for record in result.positions)),
        rejections_by_kind=dict(Counter(record.kind for record in result.rejected)),
    )


def _parse_row(row: dict[str, str | None]) -> EndgameCorpusRecord:
    fen = _clean_field(row.get("FEN"))
    if fen is None:
        raise _EndgameValidationError(
            EndgameRejectionKind.MALFORMED_FEN,
            "starting FEN is empty",
        )

    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise _EndgameValidationError(
            EndgameRejectionKind.MALFORMED_FEN,
            f"malformed FEN: {exc}",
        ) from exc

    if not board.is_valid():
        raise _EndgameValidationError(
            EndgameRejectionKind.MALFORMED_FEN,
            "malformed FEN: position is not valid",
        )

    piece_count = len(board.piece_map())
    if piece_count > _MAX_ENDGAME_PIECES:
        raise _EndgameValidationError(
            EndgameRejectionKind.TOO_MANY_PIECES,
            f"expected {_MAX_ENDGAME_PIECES} or fewer pieces on the board, got {piece_count}",
        )

    try:
        wdl = EndgameWDL.from_value(row.get("WDL"))
    except ValueError as exc:
        raise _EndgameValidationError(
            EndgameRejectionKind.INVALID_WDL,
            str(exc),
        ) from exc

    return EndgameCorpusRecord(
        start_fen=board.fen(),
        wdl=wdl,
        dtm=_parse_optional_int(row.get("DTM"), field_name="DTM", kind=EndgameRejectionKind.INVALID_DTM),
        dtz=_parse_optional_int(row.get("DTZ"), field_name="DTZ", kind=EndgameRejectionKind.INVALID_DTZ),
        source=_clean_field(row.get("Source")),
        piece_count=piece_count,
    )


def _parse_optional_int(
    value: str | None,
    *,
    field_name: str,
    kind: EndgameRejectionKind,
) -> int | None:
    cleaned = _clean_field(value)
    if cleaned is None:
        return None

    try:
        return int(cleaned)
    except ValueError as exc:
        raise _EndgameValidationError(
            kind,
            f"invalid {field_name} value {cleaned!r}",
        ) from exc


def _validate_required_columns(fieldnames: list[str] | None) -> None:
    if fieldnames is None:
        raise ValueError("endgame CSV is missing a header row")

    missing = [column for column in _REQUIRED_COLUMNS if column not in fieldnames]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"endgame CSV is missing required columns: {joined}")


def _validate_unique_columns(fieldnames: list[str]) -> None:
    duplicates = list(dict.fromkeys(name for name in fieldnames if fieldnames.count(name) > 1))
    if duplicates:
        joined = ", ".join(duplicates)
        raise ValueError(f"endgame CSV has duplicate header names: {joined}")


def _clean_field(value: str | None) -> str | None:
    if value is None:
        return None

    cleaned = value.strip()
    if cleaned == "":
        return None
    return cleaned
