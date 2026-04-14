"""Generate SearchTraceRecord JSONL from UCI engine analysis (torch-free, enriched labels)."""

from __future__ import annotations

import sys
from argparse import ArgumentParser
from pathlib import Path

import chess.engine

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.data.search_trace import (  # noqa: E402
    enrich_search_trace_records_with_tablebase_labels,
)
from neuralchessengine.data.uci_search_trace import (  # noqa: E402
    generate_trace_records_for_positions,
    load_root_positions,
    write_search_trace_jsonl,
)


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(
        description=(
            "Run a UCI engine at multiple budgets and write search-trace JSONL "
            "with engine-derived WDL/mate signals and bounded heuristics for the remaining heads."
        )
    )
    parser.add_argument("--engine", type=Path, required=True, help="Path to a UCI engine binary")
    parser.add_argument(
        "--budgets",
        type=str,
        required=True,
        help="Comma-separated budgets (depth or nodes, see --budget-mode)",
    )
    parser.add_argument("--input", type=Path, required=True, help="FEN lines file or JSONL with fen field")
    parser.add_argument(
        "--input-format",
        choices=("auto", "fen_lines", "jsonl"),
        default="auto",
        help="Position file format (default: infer from extension)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    parser.add_argument("--multipv", type=int, default=3, help="Multi-PV lines per budget (default: 3)")
    parser.add_argument(
        "--budget-mode",
        choices=("depth", "nodes"),
        default="depth",
        help="Whether budgets are search depth or node counts",
    )
    parser.add_argument(
        "--branches",
        type=int,
        default=2,
        help="Number of branch targets (default: 2, matches training defaults); labels from follow-up analysis",
    )
    parser.add_argument(
        "--tb-corpus",
        type=Path,
        default=None,
        help=(
            "Optional endgame CSV (FEN,WDL,DTM,DTZ,...) matching load_endgame_corpus; "
            "attach tb_wdl/tb_dtm/tb_dtz by position join (no Syzygy binary)"
        ),
    )
    args = parser.parse_args(argv)

    budgets = [int(part.strip()) for part in args.budgets.split(",") if part.strip()]
    if len(budgets) != len(set(budgets)):
        print("error: budgets must be unique and strictly increasing for downstream training", file=sys.stderr)
        return 2
    if budgets != sorted(budgets):
        print("error: budgets must be sorted ascending", file=sys.stderr)
        return 2

    fens = load_root_positions(args.input, args.input_format)
    if not fens:
        print("error: no positions loaded", file=sys.stderr)
        return 2

    engine = chess.engine.SimpleEngine.popen_uci(str(args.engine))
    try:
        records = generate_trace_records_for_positions(
            fens,
            budgets,
            engine,
            multipv=args.multipv,
            limit_mode=args.budget_mode,
            num_branches=args.branches,
        )
        if args.tb_corpus is not None:
            records = enrich_search_trace_records_with_tablebase_labels(
                records,
                corpus_path=args.tb_corpus,
            )
        write_search_trace_jsonl(args.output, records)
    finally:
        engine.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
