import json
import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neuralchessengine.data.game_corpus import GameSource, load_game_corpus, summarize_game_corpus


def main() -> None:
    parser = ArgumentParser(description="Summarize a PGN file for Stage 0 corpus ingestion.")
    parser.add_argument("path", type=Path, help="Path to a PGN file")
    parser.add_argument(
        "--source",
        choices=[source.value for source in GameSource],
        default=None,
        help="Optional source override applied to every parsed game",
    )
    args = parser.parse_args()

    result = load_game_corpus(args.path, source=args.source)
    summary = summarize_game_corpus(result)
    payload = {
        "path": str(args.path),
        "total_games": summary.total_games,
        "rejected_games": summary.rejected_games,
        "total_plies": summary.total_plies,
        "games_by_source": {source.value: count for source, count in summary.games_by_source.items()},
        "games_by_result": summary.games_by_result,
        "rejections_by_kind": {kind.value: count for kind, count in summary.rejections_by_kind.items()},
    }
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
