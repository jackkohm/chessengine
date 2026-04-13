import torch
from torch import nn


class SquareTokenEmbedder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.square_embed = nn.Embedding(13, config.d_model)
        self.global_proj = nn.Linear(config.global_feature_dim, config.d_model)
        self.position_embed = nn.Embedding(config.seq_len, config.d_model)

    def forward(self, board) -> torch.Tensor:
        square_emb = self.square_embed(board.square_tokens)
        global_token = self.global_proj(board.global_features).unsqueeze(1)
        tokens = torch.cat([global_token, square_emb], dim=1)
        batch_size, seq_len, _ = tokens.shape
        positions = torch.arange(seq_len, device=tokens.device, dtype=torch.long).unsqueeze(0).expand(
            batch_size, -1
        )
        return tokens + self.position_embed(positions)
