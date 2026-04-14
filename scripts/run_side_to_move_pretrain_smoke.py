from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.training.side_to_move_pretrain import run_side_to_move_pretrain_smoke


def main() -> None:
    print(run_side_to_move_pretrain_smoke())


if __name__ == "__main__":
    main()
