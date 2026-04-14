from torch import nn


class TransformerTrunk(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.ffn_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.num_layers)
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, tokens, padding_mask=None):
        return self.norm(self.encoder(tokens, src_key_padding_mask=padding_mask))
