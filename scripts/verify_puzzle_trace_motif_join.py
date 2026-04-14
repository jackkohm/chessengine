#!/usr/bin/env python3
"""Smoke-check puzzle CSV → FEN join → motif multi-hot for a search trace JSONL file."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.data.search_trace import enrich_search_trace_records_with_puzzle_motifs, load_search_trace_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_jsonl", type=Path, help="Search trace JSONL")
    parser.add_argument("puzzle_csv", type=Path, help="Lichess-style puzzle corpus CSV")
    args = parser.parse_args()

    records = load_search_trace_records(args.trace_jsonl)
    enriched = enrich_search_trace_records_with_puzzle_motifs(records, corpus_path=args.puzzle_csv)
    matched = sum(1 for r in enriched if r.motif_matched_puzzle)
    print(f"records={len(enriched)} matched_puzzle_rows={matched}")


if __name__ == "__main__":
    main()
