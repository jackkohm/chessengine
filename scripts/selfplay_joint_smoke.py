"""CPU smoke: bounded self-play → replay buffer → one joint pretrain step (no engine)."""

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import chess
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.joint import JointPretrainWeights
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.selfplay import RecentGamesBuffer, SelfPlayConfig
from neuralchessengine.training.selfplay_joint import BoundedSelfPlayJointConfig, run_selfplay_joint_train_round
from neuralchessengine.training.train_step import build_optimizer


class FirstLegalMove:
    def select_move(self, board: chess.Board) -> str:
        return min(m.uci() for m in board.legal_moves)


def main() -> None:
    parser = ArgumentParser(description="Self-play + replay + joint pretrain step (CPU smoke).")
    parser.add_argument("--games", type=int, default=2, help="New self-play games to append this round")
    parser.add_argument("--max-plies", type=int, default=16, help="Ply cap per self-play game")
    parser.add_argument("--batch-size", type=int, default=2, help="Joint batch size (sampled from buffer)")
    args = parser.parse_args()

    buf = RecentGamesBuffer(capacity=max(8, args.games * 2))
    cfg = ModelConfig()
    model = RepresentationPretrainer(cfg)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    train_cfg = BoundedSelfPlayJointConfig(
        new_games_per_round=args.games,
        batch_size=args.batch_size,
        mask_probability=0.1,
        sampling_seed=11,
        joint_batch_seed=13,
        self_play_config=SelfPlayConfig(max_plies=args.max_plies),
    )
    result = run_selfplay_joint_train_round(
        model,
        optimizer,
        buf,
        FirstLegalMove(),
        FirstLegalMove(),
        joint_weights=JointPretrainWeights(),
        device=torch.device("cpu"),
        model_config=cfg,
        train_config=train_cfg,
    )
    out = {
        "buffered_games": len(buf),
        "metrics": result.metrics,
        "mix_meta": None if result.mix_meta is None else result.mix_meta.__dict__,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
