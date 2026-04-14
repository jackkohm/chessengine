"""Smoke: run multi-regime compute allocation on the sample search-trace fixture."""

from __future__ import annotations

from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

_REPO = Path(__file__).resolve().parents[1]

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.compute_allocation import (
    ComputeRegimeSpec,
    evaluate_compute_regimes,
    rank_regimes_by_efficiency,
    select_regime_min_steps_subject_to_policy_floor,
)

import torch


def main() -> None:
    records = load_search_trace_records(_REPO / "tests/fixtures/search_traces/sample_trace.jsonl")
    batch = build_search_trace_batch(records, num_recurrent_steps=3)
    root_fens = [r.fen for r in records]

    torch.manual_seed(0)

    planner = RecurrentPlanner(ModelConfig(num_recurrent_steps=8))

    regimes = [
        ComputeRegimeSpec(name="shallow", min_steps=1, max_steps=2, halting_check=lambda _s, _o: False),
        ComputeRegimeSpec(name="deep", min_steps=1, max_steps=3, halting_check=lambda _s, _o: False),
    ]

    report = evaluate_compute_regimes(planner, batch, regimes)
    print("Per-regime metrics (subset):")
    for ev in report.regimes:
        m = ev.metrics
        print(
            f"  {ev.name}: steps={m['steps_used']:.0f} halted_early={m['halted_early']:.0f} "
            f"policy_top1={m['policy_top1_acc']:.4f} halting_benefit_mse={m['halting_benefit_mse']:.4f}"
        )

    ranked = rank_regimes_by_efficiency(report.regimes, compute_penalty=0.02)
    print("Ranked by efficiency (acc - 0.02 * steps):")
    for name, score, _ in ranked:
        print(f"  {name}: {score:.4f}")

    picked = select_regime_min_steps_subject_to_policy_floor(report.regimes, min_policy_top1=0.0)
    print(f"Min-steps regime meeting policy floor 0.0: {picked}")

    micro_report = evaluate_compute_regimes(
        planner,
        batch,
        [
            ComputeRegimeSpec(
                name="micro_smoke",
                microplan=True,
                max_steps=3,
                max_recurrent_steps_before_micro=3,
                min_steps_before_micro_trigger=2,
                min_steps_before_halting=1,
                micro_trigger=lambda step, _o: step >= 2,
                post_microplan_refinement_steps=1,
            )
        ],
        root_fens=root_fens,
    )
    m = micro_report.regimes[0].metrics
    print(
        f"Micro-plan smoke: microplan_invoked={m['microplan_invoked']:.0f} "
        f"steps_used={m['steps_used']:.0f} total_recurrent_steps={m.get('total_recurrent_steps', m['steps_used']):.0f}"
    )


if __name__ == "__main__":
    main()
