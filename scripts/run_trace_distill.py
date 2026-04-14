from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.training.distill_step import run_trace_distill


def main() -> None:
    print(run_trace_distill())


if __name__ == "__main__":
    main()
