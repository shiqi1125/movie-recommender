import torch
import torch.nn.functional as F


def in_batch_softmax(user_emb, item_emb, target_ids, logq, temperature: float):
    """Sampled softmax where the other targets in the batch serve as negatives.

    Popular items show up as negatives far more often than rare ones, which pushes
    their scores down unfairly. Subtracting log q(item), the item's sampling
    probability, corrects for that (Yi et al., 2019). Rows whose in-batch "negative" is
    actually the same item as their target are masked out.
    """
    logits = user_emb @ item_emb.T / temperature
    logits = logits - logq[target_ids].unsqueeze(0)
    same_item = target_ids.unsqueeze(0) == target_ids.unsqueeze(1)
    eye = torch.eye(len(target_ids), dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(same_item & ~eye, float("-inf"))
    labels = torch.arange(len(target_ids), device=logits.device)
    return F.cross_entropy(logits, labels)


def sampled_softmax(scores):
    """scores[:, 0] is the positive, the rest are sampled negatives."""
    labels = torch.zeros(scores.size(0), dtype=torch.long, device=scores.device)
    return F.cross_entropy(scores, labels)
