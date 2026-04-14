from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.training.pretrain import run_pretrain_smoke


def main() -> None:
    print(run_pretrain_smoke())


if __name__ == "__main__":
    main()
