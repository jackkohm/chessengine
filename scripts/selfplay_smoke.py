"""Quick local check: run a few bounded self-play games with deterministic selectors."""

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neuralchessengine.selfplay import (
    RecentGamesBuffer,
    SelfPlayConfig,
    game_history_to_pgn_string,
    play_selfplay_game,
)


class FirstLegalMove:
    def select_move(self, board: chess.Board) -> str:
        return min(m.uci() for m in board.legal_moves)


def main() -> None:
    parser = ArgumentParser(description="Smoke-test bounded self-play generation (no engine).")
    parser.add_argument("--games", type=int, default=2, help="Number of games to play")
    parser.add_argument("--max-plies", type=int, default=24, help="Ply cap per game")
    args = parser.parse_args()

    buf = RecentGamesBuffer(capacity=args.games)
    for _ in range(args.games):
        outcome = play_selfplay_game(
            FirstLegalMove(),
            FirstLegalMove(),
            config=SelfPlayConfig(max_plies=args.max_plies),
        )
        buf.push(outcome)

    payload = {
        "games": len(buf),
        "max_plies": args.max_plies,
        "sample_pgn": game_history_to_pgn_string(
            buf.as_tuple()[-1].history,
            result=buf.as_tuple()[-1].result,
            headers={"White": "FirstLegal", "Black": "FirstLegal", "Event": "selfplay_smoke"},
        )[:400],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
