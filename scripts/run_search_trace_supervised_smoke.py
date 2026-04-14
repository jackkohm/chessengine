from argparse import ArgumentParser
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.training.search_trace_supervised import run_search_trace_supervised_smoke


def main() -> None:
    parser = ArgumentParser(description="Search-trace supervised smoke training.")
    parser.add_argument(
        "--planner-checkpoint",
        type=Path,
        default=None,
        help="If set, save a deployable recurrent planner checkpoint (.pt) after the run.",
    )
    args = parser.parse_args()
    print(run_search_trace_supervised_smoke(planner_checkpoint_path=args.planner_checkpoint))


if __name__ == "__main__":
    main()
