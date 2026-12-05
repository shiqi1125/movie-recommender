import torch
import torch.nn as nn


class MatrixFactorization(nn.Module):
    """BPR matrix factorization baseline: one vector per user and per item."""

    def __init__(self, num_users: int, num_items: int, dim: int = 64):
        super().__init__()
        self.user = nn.Embedding(num_users, dim)
        self.item = nn.Embedding(num_items, dim, padding_idx=0)
        nn.init.normal_(self.user.weight, std=0.01)
        nn.init.normal_(self.item.weight, std=0.01)

    def forward(self, users, pos, neg):
        u = self.user(users)
        return (u * self.item(pos)).sum(-1), (u * self.item(neg)).sum(-1)

    @staticmethod
    def bpr_loss(pos_score, neg_score):
        return -torch.nn.functional.logsigmoid(pos_score - neg_score).mean()
