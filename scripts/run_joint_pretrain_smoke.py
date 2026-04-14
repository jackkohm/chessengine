from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.training.joint_pretrain import run_joint_pretrain_smoke


def main() -> None:
    print(run_joint_pretrain_smoke())


if __name__ == "__main__":
    main()
