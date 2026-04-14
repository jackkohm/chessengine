from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.training.search_trace_supervised import run_search_trace_supervised_smoke


def main() -> None:
    print(run_search_trace_supervised_smoke())


if __name__ == "__main__":
    main()
