from dataclasses import dataclass

from neuralchessengine.board.move_vocab import MOVE_VOCAB


@dataclass(frozen=True)
class ModelConfig:
    move_vocab_size: int = len(MOVE_VOCAB)
    # One global token plus 64 board squares (fixed square order).
    seq_len: int = 65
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
