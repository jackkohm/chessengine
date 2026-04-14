from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.training.repetition_pretrain import run_repetition_pretrain_smoke


def main() -> None:
    print(run_repetition_pretrain_smoke())


if __name__ == "__main__":
    main()
