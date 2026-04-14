"""CUDA smoke: joint Stage 1 pretraining on a PGN file via `run_joint_pretrain_corpus_smoke`."""

import argparse
from pathlib import Path

from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.training.joint_pretrain import run_joint_pretrain_corpus_smoke


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pgn",
        type=Path,
        default=repo_root / "tests/fixtures/pgn/human_games.pgn",
        help="Path to a PGN file (default: bundled human fixture)",
    )
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    print(
        run_joint_pretrain_corpus_smoke(
            args.pgn,
            num_steps=args.steps,
            batch_size=args.batch_size,
        )
    )


if __name__ == "__main__":
    main()
