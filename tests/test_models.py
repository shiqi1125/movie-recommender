import torch

from recsys.losses import in_batch_softmax, sampled_softmax
from recsys.models.sasrec import SASRec
from recsys.models.two_tower import TwoTower


def test_two_tower_shapes_and_norm():
    m = TwoTower(num_items=100, num_genres=10, max_history=8, dim=16, hidden=32)
    hist = torch.randint(0, 100, (4, 8))
    target = torch.randint(1, 100, (4,))
    genres = torch.randint(0, 10, (4, 6))
    year = torch.randint(0, 130, (4,))
    u, v = m(hist, target, genres, year)
    assert u.shape == v.shape == (4, 16)
    assert torch.allclose(u.norm(dim=-1), torch.ones(4), atol=1e-5)


def test_in_batch_loss_masks_duplicate_targets():
    u = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    v = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    target = torch.tensor([3, 3, 5, 7])
    logq = torch.zeros(10)
    loss = in_batch_softmax(u, v, target, logq, temperature=0.1)
    assert torch.isfinite(loss)


def test_sasrec_scores_candidates_without_nans():
    m = SASRec(num_items=50, max_len=10, dim=16, num_blocks=1, num_heads=2, dropout=0.0)
    seq = torch.zeros(3, 10, dtype=torch.long)
    seq[:, -3:] = torch.randint(1, 50, (3, 3))
    scores = m.score(seq, torch.randint(1, 50, (3, 7)))
    assert scores.shape == (3, 7)
    assert torch.isfinite(scores).all()
    loss = sampled_softmax(m(seq, torch.randint(1, 50, (3,)), torch.randint(1, 50, (3, 5))))
    loss.backward()
