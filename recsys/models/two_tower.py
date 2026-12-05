import torch
import torch.nn as nn
import torch.nn.functional as F


class ItemTower(nn.Module):
    """Item id + genres + release year -> normalized embedding."""

    def __init__(self, num_items: int, num_genres: int, dim: int, hidden: int):
        super().__init__()
        self.item = nn.Embedding(num_items, dim, padding_idx=0)
        self.genre = nn.EmbeddingBag(num_genres, dim // 2, mode="mean", padding_idx=0)
        self.year = nn.Embedding(131, dim // 4)
        self.mlp = nn.Sequential(
            nn.Linear(dim + dim // 2 + dim // 4, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, item_idx, genres, year):
        x = torch.cat([self.item(item_idx), self.genre(genres), self.year(year)], dim=-1)
        return F.normalize(self.mlp(x), dim=-1)


class UserTower(nn.Module):
    """Encodes a user from their recent items. Recent items get more weight through a
    learned per-position weight, so the tower works for users never seen in training."""

    def __init__(self, item_embedding: nn.Embedding, max_history: int, dim: int, hidden: int):
        super().__init__()
        self.item = item_embedding
        self.position_weight = nn.Parameter(torch.zeros(max_history))
        self.mlp = nn.Sequential(nn.Linear(dim * 2, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, history):
        mask = (history > 0).float()
        emb = self.item(history)
        w = torch.softmax(self.position_weight.masked_fill(mask == 0, -1e9), dim=-1) * mask
        weighted = (emb * w.unsqueeze(-1)).sum(1)
        mean = (emb * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return F.normalize(self.mlp(torch.cat([weighted, mean], dim=-1)), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, num_items: int, num_genres: int, max_history: int, dim: int = 64,
                 hidden: int = 256, temperature: float = 0.05):
        super().__init__()
        self.items = ItemTower(num_items, num_genres, dim, hidden)
        self.users = UserTower(self.items.item, max_history, dim, hidden)
        self.temperature = temperature

    def item_embeddings(self, item_idx, genres, year):
        return self.items(item_idx, genres, year)

    def user_embeddings(self, history):
        return self.users(history)

    def forward(self, history, target, genres, year):
        u = self.users(history)
        v = self.items(target, genres, year)
        return u, v
