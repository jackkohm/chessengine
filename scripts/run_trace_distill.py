from argparse import ArgumentParser
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.training.distill_step import run_trace_distill


def main() -> None:
    parser = ArgumentParser(description="Search-trace distillation smoke.")
    parser.add_argument(
        "--planner-checkpoint",
        type=Path,
        default=None,
        help="If set, save a deployable recurrent planner checkpoint (.pt) after the run.",
    )
    args = parser.parse_args()
    print(run_trace_distill(planner_checkpoint_path=args.planner_checkpoint))


if __name__ == "__main__":
    main()
