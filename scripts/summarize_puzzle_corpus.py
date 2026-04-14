import json
from argparse import ArgumentParser
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.data.puzzle_corpus import PuzzleSource, load_puzzle_corpus, summarize_puzzle_corpus


def main() -> None:
    parser = ArgumentParser(description="Summarize a tactical puzzle CSV for Stage 0 corpus ingestion.")
    parser.add_argument("path", type=Path, help="Path to a puzzle CSV file")
    parser.add_argument(
        "--source",
        choices=[source.value for source in PuzzleSource],
        default=None,
        help="Optional source override applied to every parsed puzzle",
    )
    args = parser.parse_args()

    result = load_puzzle_corpus(args.path, source=args.source)
    summary = summarize_puzzle_corpus(result)
    payload = {
        "path": str(args.path),
        "accepted_puzzles": summary.accepted_puzzles,
        "rejected_puzzles": summary.rejected_puzzles,
        "total_solution_plies": summary.total_solution_plies,
        "theme_frequencies": summary.theme_frequencies,
        "puzzles_by_source": {source.value: count for source, count in summary.puzzles_by_source.items()},
        "rejections_by_kind": {kind.value: count for kind, count in summary.rejections_by_kind.items()},
    }
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
