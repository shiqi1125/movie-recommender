import torch
import torch.nn as nn


class SASRec(nn.Module):
    """Self-attentive sequential recommender (Kang & McAuley, 2018).

    A causal Transformer over the user's item sequence; the last position's hidden
    state is the user representation, scored against item embeddings by dot product.
    Used here as the ranking stage over candidates from the two-tower retriever.
    """

    def __init__(self, num_items: int, max_len: int, dim: int = 64, num_blocks: int = 2,
                 num_heads: int = 2, dropout: float = 0.2):
        super().__init__()
        self.item = nn.Embedding(num_items, dim, padding_idx=0)
        self.pos = nn.Embedding(max_len, dim)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=num_heads, dim_feedforward=dim * 4, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        causal = torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", causal, persistent=False)

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: [B, L] left-padded item ids -> [B, D] state at the last position."""
        L = seq.size(1)
        positions = torch.arange(L, device=seq.device).unsqueeze(0)
        x = self.item(seq) * (self.item.embedding_dim ** 0.5) + self.pos(positions)
        # Zero the padded positions instead of masking them as keys: with left padding a
        # key mask would leave the first query rows with nothing to attend to (NaN).
        x = self.dropout(x) * (seq > 0).unsqueeze(-1)
        h = self.encoder(x, mask=self.causal_mask[:L, :L])
        return self.norm(h[:, -1])

    def score(self, seq: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """candidates: [B, C] item ids -> [B, C] scores."""
        h = self.encode(seq)
        return torch.einsum("bd,bcd->bc", h, self.item(candidates))

    def forward(self, seq, positive, negatives):
        cands = torch.cat([positive.unsqueeze(1), negatives], dim=1)
        return self.score(seq, cands)
