from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from neuralchessengine.data.batch import collate_trace_batch
    from neuralchessengine.data.game_corpus import (
        GameCorpusLoadResult,
        GameCorpusRecord,
        GameCorpusSummary,
        GameSource,
        PgnGameHeaders,
        RejectedGameRecord,
        RejectionKind,
        load_game_corpus,
        summarize_game_corpus,
    )
    from neuralchessengine.data.schema import TraceBatch
    from neuralchessengine.data.synthetic import build_synthetic_trace_batch
    from neuralchessengine.data.search_trace import SearchBranch, SearchTraceRecord, SearchSnapshot, load_search_trace_records
    from neuralchessengine.data.search_trace_batch import SearchTraceBatch, build_search_trace_batch

__all__ = [
    "SearchSnapshot",
    "SearchBranch",
    "SearchTraceRecord",
    "SearchTraceBatch",
    "TraceBatch",
    "GameSource",
    "RejectionKind",
    "PgnGameHeaders",
    "GameCorpusRecord",
    "RejectedGameRecord",
    "GameCorpusLoadResult",
    "GameCorpusSummary",
    "build_synthetic_trace_batch",
    "build_search_trace_batch",
    "collate_trace_batch",
    "load_game_corpus",
    "load_search_trace_records",
    "summarize_game_corpus",
]

_EXPORT_MODULES = {
    "SearchSnapshot": "neuralchessengine.data.search_trace",
    "SearchBranch": "neuralchessengine.data.search_trace",
    "SearchTraceRecord": "neuralchessengine.data.search_trace",
    "SearchTraceBatch": "neuralchessengine.data.search_trace_batch",
    "TraceBatch": "neuralchessengine.data.schema",
    "GameSource": "neuralchessengine.data.game_corpus",
    "RejectionKind": "neuralchessengine.data.game_corpus",
    "PgnGameHeaders": "neuralchessengine.data.game_corpus",
    "GameCorpusRecord": "neuralchessengine.data.game_corpus",
    "RejectedGameRecord": "neuralchessengine.data.game_corpus",
    "GameCorpusLoadResult": "neuralchessengine.data.game_corpus",
    "GameCorpusSummary": "neuralchessengine.data.game_corpus",
    "build_synthetic_trace_batch": "neuralchessengine.data.synthetic",
    "build_search_trace_batch": "neuralchessengine.data.search_trace_batch",
    "collate_trace_batch": "neuralchessengine.data.batch",
    "load_game_corpus": "neuralchessengine.data.game_corpus",
    "load_search_trace_records": "neuralchessengine.data.search_trace",
    "summarize_game_corpus": "neuralchessengine.data.game_corpus",
}


def __getattr__(name: str) -> Any:
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_EXPORT_MODULES[name])
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
