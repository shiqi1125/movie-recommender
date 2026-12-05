import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

MAX_GENRES = 6


def load_meta(processed: str | Path) -> dict:
    return json.loads((Path(processed) / "meta.json").read_text())


def pad_left(seq, length: int) -> np.ndarray:
    seq = list(seq)[-length:]
    out = np.zeros(length, dtype=np.int64)
    if seq:
        out[-len(seq):] = seq
    return out


class ItemTable:
    """Item features as dense tensors indexed by item_idx."""

    def __init__(self, processed: str | Path, num_items: int):
        df = pd.read_parquet(Path(processed) / "items")
        self.genres = torch.zeros(num_items, MAX_GENRES, dtype=torch.long)
        self.year = torch.zeros(num_items, dtype=torch.long)
        self.popularity = torch.zeros(num_items, dtype=torch.float)
        self.title = {}
        self.movie_id = np.zeros(num_items, dtype=np.int64)
        for row in df.itertuples(index=False):
            g = list(row.genre_ids)[:MAX_GENRES] if row.genre_ids is not None else []
            self.genres[row.item_idx, : len(g)] = torch.tensor(g, dtype=torch.long)
            self.year[row.item_idx] = max(0, min(int(row.year) - 1900, 130)) if row.year else 0
            self.popularity[row.item_idx] = float(row.popularity)
            self.title[row.item_idx] = row.title
            self.movie_id[row.item_idx] = row.movieId
        self.idx_of_movie = {int(m): i for i, m in enumerate(self.movie_id) if m}

    def sampling_logq(self) -> torch.Tensor:
        """log of each item's chance to appear as an in-batch negative, used for logQ
        correction. Smoothed so items never seen in training are not infinitely rare."""
        p = self.popularity + 1.0
        return torch.log(p / p.sum())


class RetrievalDataset(Dataset):
    """(history, target) pairs for the two-tower model."""

    def __init__(self, processed: str | Path, max_history: int):
        df = pd.read_parquet(Path(processed) / "train_examples", columns=["history", "target"])
        self.history = df["history"].to_numpy()
        self.target = df["target"].to_numpy()
        self.max_history = max_history

    def __len__(self) -> int:
        return len(self.target)

    def __getitem__(self, i):
        return (
            torch.from_numpy(pad_left(self.history[i], self.max_history)),
            torch.tensor(self.target[i], dtype=torch.long),
        )


class InteractionDataset(Dataset):
    """(user, item) positives for the matrix factorization baseline."""

    def __init__(self, processed: str | Path):
        df = pd.read_parquet(Path(processed) / "train_examples", columns=["user_idx", "target"])
        self.user = df["user_idx"].to_numpy()
        self.target = df["target"].to_numpy()

    def __len__(self) -> int:
        return len(self.target)

    def __getitem__(self, i):
        return torch.tensor(self.user[i], dtype=torch.long), torch.tensor(self.target[i], dtype=torch.long)


class SequenceDataset(Dataset):
    """Next-item examples for SASRec with sampled negatives."""

    def __init__(self, processed: str | Path, max_history: int, num_items: int, num_negatives: int):
        df = pd.read_parquet(Path(processed) / "train_examples", columns=["history", "target"])
        self.history = df["history"].to_numpy()
        self.target = df["target"].to_numpy()
        self.max_history = max_history
        self.num_items = num_items
        self.num_negatives = num_negatives

    def __len__(self) -> int:
        return len(self.target)

    def __getitem__(self, i):
        hist = pad_left(self.history[i], self.max_history)
        negs = np.random.randint(1, self.num_items, size=self.num_negatives)
        return torch.from_numpy(hist), torch.tensor(self.target[i]), torch.from_numpy(negs)


class EvalUsers:
    """Users with a history before the cutoff and at least one positive in the window."""

    def __init__(self, processed: str | Path, split: str, max_history: int):
        hist = pd.read_parquet(Path(processed) / "user_histories")
        tgt = pd.read_parquet(Path(processed) / f"{split}_targets")
        df = hist.merge(tgt, on="user_idx")
        self.user_idx = df["user_idx"].to_numpy()
        self.history = np.stack([pad_left(h, max_history) for h in df["history"]])
        self.targets = [set(t) for t in df["targets"]]
        self.seen = [set(h) for h in df["history"]]

    def __len__(self) -> int:
        return len(self.user_idx)
