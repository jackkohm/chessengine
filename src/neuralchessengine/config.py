from dataclasses import dataclass

from neuralchessengine.board.move_vocab import MOVE_VOCAB
from neuralchessengine.data.motif_constants import TACTICAL_MOTIF_DIM


@dataclass(frozen=True)
class ModelConfig:
    move_vocab_size: int = len(MOVE_VOCAB)
    history_len: int = 8
    history_vocab_size: int = len(MOVE_VOCAB) + 1
    # One global token, 64 board squares, and up to `history_len` move-history tokens.
    seq_len: int = 73
    global_feature_dim: int = 15
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 4
    ffn_dim: int = 1024
    dropout: float = 0.0
    num_recurrent_steps: int = 4
    move_quality_bins: int = 8
    collapse_bins: int = 4
    mate_distance_bins: int = 6
    conversion_bins: int = 4
    num_branches: int = 2
    branch_continuation_buckets: int = 64
    motif_dim: int = TACTICAL_MOTIF_DIM
