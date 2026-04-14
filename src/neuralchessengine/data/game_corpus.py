from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import chess
import chess.pgn

from neuralchessengine.board.history import GameHistory, replay_game_history


class GameSource(str, Enum):
    HUMAN = "human"
    ENGINE = "engine"
    SELFPLAY = "selfplay"
    UNKNOWN = "unknown"

    @classmethod
    def from_value(cls, value: "GameSource | str | None") -> "GameSource":
        if isinstance(value, cls):
            return value
        if value is None:
            return cls.UNKNOWN
        normalized = value.strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        return cls.UNKNOWN


class RejectionKind(str, Enum):
    MALFORMED_PGN = "malformed_pgn"
    ILLEGAL_MOVE_SEQUENCE = "illegal_move_sequence"
    ZERO_MOVE_GAME = "zero_move_game"


@dataclass(frozen=True)
class PgnGameHeaders:
    event: str | None = None
    site: str | None = None
    date: str | None = None
    round: str | None = None
    white: str | None = None
    black: str | None = None
    white_elo: int | None = None
    black_elo: int | None = None
    opening: str | None = None
    eco: str | None = None
    time_control: str | None = None
    termination: str | None = None


@dataclass(frozen=True)
class GameCorpusRecord:
    history: GameHistory
    source: GameSource
    result: str
    plies_count: int
    headers: PgnGameHeaders


@dataclass(frozen=True)
class RejectedGameRecord:
    index: int
    source: GameSource
    kind: RejectionKind
    reason: str
    headers: PgnGameHeaders


@dataclass(frozen=True)
class GameCorpusLoadResult:
    games: tuple[GameCorpusRecord, ...]
    rejected: tuple[RejectedGameRecord, ...]


@dataclass(frozen=True)
class GameCorpusSummary:
    total_games: int
    rejected_games: int
    total_plies: int
    games_by_source: dict[GameSource, int]
    games_by_result: dict[str, int]
    rejections_by_kind: dict[RejectionKind, int]


class _QuietGameBuilder(chess.pgn.GameBuilder):
    def handle_error(self, error: Exception) -> None:
        self.game.errors.append(error)


def load_game_corpus(path: Path, source: GameSource | str | None = None) -> GameCorpusLoadResult:
    games: list[GameCorpusRecord] = []
    rejected: list[RejectedGameRecord] = []

    with path.open("r", encoding="utf-8") as handle:
        index = 0
        while True:
            game = chess.pgn.read_game(handle, Visitor=_QuietGameBuilder)
            if game is None:
                break

            index += 1
            headers = _extract_headers(game.headers)
            resolved_source = _resolve_source(game.headers, source)
            parser_errors = tuple(getattr(game, "errors", ()))

            if parser_errors:
                rejected.append(
                    RejectedGameRecord(
                        index=index,
                        source=resolved_source,
                        kind=_classify_parser_errors(parser_errors),
                        reason=_format_parser_error(parser_errors),
                        headers=headers,
                    )
                )
                continue

            moves = tuple(move.uci() for move in game.mainline_moves())
            if not moves:
                rejected.append(
                    RejectedGameRecord(
                        index=index,
                        source=resolved_source,
                        kind=RejectionKind.ZERO_MOVE_GAME,
                        reason="game has no moves",
                        headers=headers,
                    )
                )
                continue

            history = GameHistory(
                start_fen=_extract_start_fen(game.headers),
                moves=moves,
            )

            try:
                replay_game_history(history, history_len=1)
            except ValueError as exc:
                rejected.append(
                    RejectedGameRecord(
                        index=index,
                        source=resolved_source,
                        kind=_classify_replay_error(exc),
                        reason=str(exc),
                        headers=headers,
                    )
                )
                continue

            games.append(
                GameCorpusRecord(
                    history=history,
                    source=resolved_source,
                    result=game.headers.get("Result", "*") or "*",
                    plies_count=len(moves),
                    headers=headers,
                )
            )

    return GameCorpusLoadResult(
        games=tuple(games),
        rejected=tuple(rejected),
    )


def summarize_game_corpus(result: GameCorpusLoadResult) -> GameCorpusSummary:
    return GameCorpusSummary(
        total_games=len(result.games),
        rejected_games=len(result.rejected),
        total_plies=sum(game.plies_count for game in result.games),
        games_by_source=dict(Counter(game.source for game in result.games)),
        games_by_result=dict(Counter(game.result for game in result.games)),
        rejections_by_kind=dict(Counter(rejection.kind for rejection in result.rejected)),
    )


def _resolve_source(headers: chess.pgn.Headers, source: GameSource | str | None) -> GameSource:
    if source is not None:
        return GameSource.from_value(source)
    for key in ("GameSource", "Source"):
        resolved = GameSource.from_value(_clean_header_value(headers.get(key)))
        if resolved is not GameSource.UNKNOWN:
            return resolved
    return GameSource.UNKNOWN


def _extract_headers(headers: chess.pgn.Headers) -> PgnGameHeaders:
    return PgnGameHeaders(
        event=_clean_header_value(headers.get("Event")),
        site=_clean_header_value(headers.get("Site")),
        date=_clean_header_value(headers.get("Date")),
        round=_clean_header_value(headers.get("Round")),
        white=_clean_header_value(headers.get("White")),
        black=_clean_header_value(headers.get("Black")),
        white_elo=_parse_int_header(headers.get("WhiteElo")),
        black_elo=_parse_int_header(headers.get("BlackElo")),
        opening=_clean_header_value(headers.get("Opening")),
        eco=_clean_header_value(headers.get("ECO")),
        time_control=_clean_header_value(headers.get("TimeControl")),
        termination=_clean_header_value(headers.get("Termination")),
    )


def _extract_start_fen(headers: chess.pgn.Headers) -> str:
    return _clean_header_value(headers.get("FEN")) or chess.STARTING_FEN


def _clean_header_value(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if cleaned in {"", "?", "*", "????.??.??"}:
        return None
    return cleaned


def _parse_int_header(value: str | None) -> int | None:
    cleaned = _clean_header_value(value)
    if cleaned is None:
        return None
    return int(cleaned) if cleaned.isdigit() else None


def _classify_parser_errors(errors: tuple[Exception, ...]) -> RejectionKind:
    if any(isinstance(error, chess.IllegalMoveError) for error in errors):
        return RejectionKind.ILLEGAL_MOVE_SEQUENCE
    return RejectionKind.MALFORMED_PGN


def _format_parser_error(errors: tuple[Exception, ...]) -> str:
    first_error = errors[0]
    if _classify_parser_errors(errors) is RejectionKind.ILLEGAL_MOVE_SEQUENCE:
        return str(first_error)
    return f"malformed PGN: {first_error}"


def _classify_replay_error(error: ValueError) -> RejectionKind:
    if str(error).startswith("illegal replay move"):
        return RejectionKind.ILLEGAL_MOVE_SEQUENCE
    return RejectionKind.MALFORMED_PGN
