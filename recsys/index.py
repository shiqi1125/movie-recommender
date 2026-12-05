from pathlib import Path

import faiss
import numpy as np


def build(item_emb: np.ndarray, kind: str = "hnsw") -> faiss.Index:
    """Inner-product index over L2-normalized item embeddings. Row i is item_idx i;
    row 0 is the padding item and is zeroed so it never ranks."""
    emb = np.ascontiguousarray(item_emb.astype(np.float32))
    emb[0] = 0.0
    d = emb.shape[1]
    if kind == "flat":
        index = faiss.IndexFlatIP(d)
    elif kind == "hnsw":
        index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 128
    else:
        raise ValueError(f"unknown index kind {kind}")
    index.add(emb)
    return index


def save(index: faiss.Index, path: str | Path) -> None:
    faiss.write_index(index, str(path))


def load(path: str | Path) -> faiss.Index:
    return faiss.read_index(str(path))


def search(index: faiss.Index, user_emb: np.ndarray, k: int, exclude: list[set[int]] | None = None):
    """Top-k item ids per user, optionally dropping items each user has already seen."""
    extra = max((len(e) for e in exclude), default=0) if exclude else 0
    _, ids = index.search(np.ascontiguousarray(user_emb.astype(np.float32)), k + extra + 1)
    out = []
    for row, items in enumerate(ids):
        seen = exclude[row] if exclude else set()
        keep = [int(i) for i in items if i > 0 and int(i) not in seen]
        out.append(keep[:k])
    return out
