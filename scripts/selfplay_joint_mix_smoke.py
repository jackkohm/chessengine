"""CPU smoke: one mixed round (fresh + replay + PGN corpus) → joint pretrain step."""

from __future__ import annotations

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
from neuralchessengine.data.game_corpus import load_game_corpus
from neuralchessengine.pretrain.joint import JointPretrainWeights
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.selfplay import RecentGamesBuffer, SelfPlayConfig
from neuralchessengine.training.selfplay_joint import (
    BoundedSelfPlayJointConfig,
    SelfPlayJointMixSpec,
    run_selfplay_joint_train_round_detailed,
)
from neuralchessengine.training.train_step import build_optimizer


class FirstLegalMove:
    def select_move(self, board: chess.Board) -> str:
        return min(m.uci() for m in board.legal_moves)


def main() -> None:
    parser = ArgumentParser(description="Mixed self-play + replay + corpus joint step (CPU smoke).")
    parser.add_argument(
        "--pgn",
        type=Path,
        default=Path("tests/fixtures/pgn/human_games.pgn"),
        help="PGN file for corpus slots",
    )
    parser.add_argument("--max-plies", type=int, default=8, help="Ply cap per fresh self-play game")
    parser.add_argument("--batch-size", type=int, default=3, help="Must be fresh+replay+corpus")
    args = parser.parse_args()

    loaded = load_game_corpus(args.pgn)
    if not loaded.games:
        raise SystemExit(f"No games parsed from {args.pgn}")

    fresh, replay, corpus = 1, 1, 1
    if fresh + replay + corpus != args.batch_size:
        raise SystemExit("--batch-size must equal fresh+replay+corpus (fixed to 1+1+1 in this smoke)")

    buf = RecentGamesBuffer(capacity=16)
    cfg = ModelConfig()
    model = RepresentationPretrainer(cfg)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    train_cfg = BoundedSelfPlayJointConfig(
        new_games_per_round=fresh,
        batch_size=args.batch_size,
        mask_probability=0.1,
        sampling_seed=0,
        joint_batch_seed=13,
        replay_sampling_seed=11,
        corpus_sampling_seed=17,
        self_play_config=SelfPlayConfig(max_plies=args.max_plies),
        mix=SelfPlayJointMixSpec(fresh_slots=fresh, replay_slots=replay, corpus_slots=corpus),
        corpus_records=tuple(loaded.games),
    )
    result = run_selfplay_joint_train_round_detailed(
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
    meta = result.mix_meta
    out = {
        "buffered_games": len(buf),
        "metrics": result.metrics,
        "mix": None
        if meta is None
        else {
            "slot_sources": meta.slot_sources,
            "counts": meta.counts,
            "joint_batch_seed": meta.joint_batch_seed,
            "replay_sampling_seed": meta.replay_sampling_seed,
            "corpus_sampling_seed": meta.corpus_sampling_seed,
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
