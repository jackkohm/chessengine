from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.training.supervised import run_smoke_train


def main() -> None:
    print(run_smoke_train())


if __name__ == "__main__":
    main()
