import torch

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import MOVE_VOCAB, move_to_index
from neuralchessengine.data.batch import collate_trace_batch

_TRACE_FIXTURES = [
    {
        "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "best_move": "c7c5",
        "wdl": [0.33, 0.34, 0.33],
        "mate_distance": [0, 0, 0, 1, 0, 0],
        "conversion": [0, 1, 0, 0],
        "move_quality": [0, 0, 0, 0, 1, 0, 0, 0],
        "collapse": [0, 1, 0, 0],
        "uncertainty": 0.35,
        "halting": 0.0,
    },
    {
        "fen": "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
        "best_move": "g2g3",
        "wdl": [0.10, 0.80, 0.10],
        "mate_distance": [0, 0, 1, 0, 0, 0],
        "conversion": [1, 0, 0, 0],
        "move_quality": [0, 0, 1, 0, 0, 0, 0, 0],
        "collapse": [1, 0, 0, 0],
        "uncertainty": 0.05,
        "halting": 1.0,
    },
]


def build_synthetic_trace_batch(batch_size: int = 4):
    fixtures = [_TRACE_FIXTURES[idx % len(_TRACE_FIXTURES)] for idx in range(batch_size)]
    board = encode_fens([fixture["fen"] for fixture in fixtures])
    policy_indices = torch.tensor([move_to_index(fixture["best_move"]) for fixture in fixtures], dtype=torch.long)
    wdl_targets = torch.tensor([fixture["wdl"] for fixture in fixtures], dtype=torch.float32)
    mate_distance_targets = torch.tensor([fixture["mate_distance"] for fixture in fixtures], dtype=torch.float32)
    conversion_targets = torch.tensor([fixture["conversion"] for fixture in fixtures], dtype=torch.float32)
    move_quality_targets = torch.tensor([fixture["move_quality"] for fixture in fixtures], dtype=torch.float32)
    collapse_targets = torch.tensor([fixture["collapse"] for fixture in fixtures], dtype=torch.float32)
    uncertainty_targets = torch.tensor([fixture["uncertainty"] for fixture in fixtures], dtype=torch.float32)
    halting_targets = torch.tensor([fixture["halting"] for fixture in fixtures], dtype=torch.float32)
    return collate_trace_batch(
        board=board,
        policy_indices=policy_indices,
        wdl_targets=wdl_targets,
        mate_distance_targets=mate_distance_targets,
        conversion_targets=conversion_targets,
        move_quality_targets=move_quality_targets,
        collapse_targets=collapse_targets,
        uncertainty_targets=uncertainty_targets,
        halting_targets=halting_targets,
        vocab_size=len(MOVE_VOCAB),
    )
