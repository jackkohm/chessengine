import json
from argparse import ArgumentParser
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_summary import summarize_search_trace_records


def main() -> None:
    parser = ArgumentParser(description="Summarize a JSONL search-trace corpus for Stage 0 auditing.")
    parser.add_argument("path", type=Path, help="Path to a search-trace JSONL file")
    args = parser.parse_args()

    summary = summarize_search_trace_records(load_search_trace_records(args.path))
    payload = {
        "path": str(args.path),
        "total_records": summary.total_records,
        "snapshot_count_frequencies": summary.snapshot_count_frequencies,
        "budget_schedule_frequencies": {
            _format_budget_schedule(schedule): count
            for schedule, count in summary.budget_schedule_frequencies.items()
        },
        "average_branch_count": summary.average_branch_count,
        "average_top_move_churn": summary.average_top_move_churn,
        "label_coverage_counts": summary.label_coverage_counts,
    }
    print(json.dumps(payload, sort_keys=True))


def _format_budget_schedule(schedule: tuple[int, ...]) -> str:
    if not schedule:
        return "<empty>"
    return ",".join(str(budget) for budget in schedule)


if __name__ == "__main__":
    main()
