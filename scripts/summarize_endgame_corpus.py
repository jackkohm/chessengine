import json
from argparse import ArgumentParser
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.data.endgame_corpus import load_endgame_corpus, summarize_endgame_corpus


def main() -> None:
    parser = ArgumentParser(description="Summarize a Stage 0 endgame/tablebase CSV corpus.")
    parser.add_argument("path", type=Path, help="Path to an endgame/tablebase CSV file")
    args = parser.parse_args()

    result = load_endgame_corpus(args.path)
    summary = summarize_endgame_corpus(result)
    payload = {
        "path": str(args.path),
        "accepted_positions": summary.accepted_positions,
        "rejected_positions": summary.rejected_positions,
        "result_frequencies": {
            result_type.value: count
            for result_type, count in summary.result_frequencies.items()
        },
        "piece_count_frequencies": {
            str(piece_count): count
            for piece_count, count in summary.piece_count_frequencies.items()
        },
        "rejections_by_kind": {
            rejection_kind.value: count
            for rejection_kind, count in summary.rejections_by_kind.items()
        },
    }
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
