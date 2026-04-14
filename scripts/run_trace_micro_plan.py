from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.search.micro_planner import run_trace_micro_plan


def main() -> None:
    print(run_trace_micro_plan())


if __name__ == "__main__":
    main()
