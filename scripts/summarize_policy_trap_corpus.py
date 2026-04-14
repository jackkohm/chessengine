import json
from argparse import ArgumentParser
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.data.policy_trap_corpus import load_policy_trap_corpus, summarize_policy_trap_corpus


def main() -> None:
    parser = ArgumentParser(
        description="Summarize a policy-trap CSV corpus (Stage 0 adversarial ingestion)."
    )
    parser.add_argument("path", type=Path, help="Path to a policy-trap CSV file")
    args = parser.parse_args()

    result = load_policy_trap_corpus(args.path)
    summary = summarize_policy_trap_corpus(result)
    payload = {
        "path": str(args.path),
        "accepted_records": summary.accepted_records,
        "rejected_records": summary.rejected_records,
        "theme_frequencies": summary.theme_frequencies,
        "source_frequencies": summary.source_frequencies,
        "rejections_by_kind": {
            kind.value: count for kind, count in summary.rejections_by_kind.items()
        },
    }
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
