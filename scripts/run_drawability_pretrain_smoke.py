from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.training.drawability_pretrain import run_drawability_pretrain_smoke


def main() -> None:
    print(run_drawability_pretrain_smoke())


if __name__ == "__main__":
    main()
