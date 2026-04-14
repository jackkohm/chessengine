from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from neuralchessengine.data.search_trace import SearchTraceRecord


@dataclass(frozen=True)
class SearchTraceCorpusSummary:
    total_records: int
    snapshot_count_frequencies: dict[int, int]
    budget_schedule_frequencies: dict[tuple[int, ...], int]
    average_branch_count: float
    average_top_move_churn: float
    label_coverage_counts: dict[str, int]


def summarize_search_trace_records(records: Sequence[SearchTraceRecord]) -> SearchTraceCorpusSummary:
    total_records = len(records)
    snapshot_count_frequencies = dict(
        sorted(Counter(len(record.snapshots) for record in records).items())
    )
    budget_schedule_frequencies = dict(
        sorted(
            Counter(tuple(snapshot.budget for snapshot in record.snapshots) for record in records).items()
        )
    )

    average_branch_count = 0.0
    average_top_move_churn = 0.0
    if total_records:
        average_branch_count = sum(len(record.branches) for record in records) / total_records
        average_top_move_churn = sum(_top_move_churn(record) for record in records) / total_records

    return SearchTraceCorpusSummary(
        total_records=total_records,
        snapshot_count_frequencies=snapshot_count_frequencies,
        budget_schedule_frequencies=budget_schedule_frequencies,
        average_branch_count=average_branch_count,
        average_top_move_churn=average_top_move_churn,
        label_coverage_counts={
            "wdl": sum(_has_label(record.wdl) for record in records),
            "mate_distance": sum(_has_label(record.mate_distance) for record in records),
            "conversion": sum(_has_label(record.conversion) for record in records),
            "move_quality": sum(_has_label(record.move_quality) for record in records),
            "collapse": sum(_has_label(record.collapse) for record in records),
        },
    )


def _top_move_churn(record: SearchTraceRecord) -> float:
    if len(record.snapshots) < 2:
        return 0.0

    top_moves = [
        snapshot.ranked_moves[0] if snapshot.ranked_moves else None
        for snapshot in record.snapshots
    ]
    adjacent_changes = sum(
        earlier != later
        for earlier, later in zip(top_moves, top_moves[1:], strict=False)
    )
    return adjacent_changes / (len(top_moves) - 1)


def _has_label(values: tuple[float, ...]) -> bool:
    return any(value != 0 for value in values)
