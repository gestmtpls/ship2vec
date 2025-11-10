import torch
import torch.nn as nn

class ShipEncoder(nn.Module):
    def __init__(self, feature_dim=5, embed_dim=64, num_layers=4, num_heads=4):
        super().__init__()

        # 1) Convert input features to embedding dimension
        self.input_projection = nn.Linear(feature_dim, embed_dim)

        # 2) Learnable positional encoding (sequence order awareness)
        self.positional_encoding = nn.Parameter(torch.randn(1, 128, embed_dim))

        # 3) Transformer Encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 4) Pool across time → get a single embedding vector per sequence
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        # x: (batch, seq_len, feature_dim)
        x = self.input_projection(x) + self.positional_encoding[:, :x.size(1), :]
        x = self.transformer(x)
        x = self.pool(x.transpose(1, 2)).squeeze(-1)   # (batch, embed_dim)
        return x
