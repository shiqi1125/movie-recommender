"""Offline evaluation of the two-stage pipeline against baselines.

For every user in the split:
  1. retrieval: user tower embedding -> FAISS top-K, excluding already-seen items
  2. ranking: SASRec re-scores the K candidates
Reports Recall@k for retrieval and the full pipeline, NDCG@10 for the final ranking,
and compares against popularity and matrix factorization on the same users, with
bootstrap confidence intervals. Everything is logged to MLflow.

    python -m recsys.evaluate --split test
"""
import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import torch
import yaml

from . import index as faiss_index
from .data import EvalUsers, ItemTable, load_meta
from .metrics import bootstrap_ci, ndcg_at_k, paired_bootstrap_p, recall_at_k
from .models.mf import MatrixFactorization
from .models.sasrec import SASRec
from .models.two_tower import TwoTower


@torch.inference_mode()
def item_embeddings(model: TwoTower, items: ItemTable, num_items: int, batch: int = 8192) -> np.ndarray:
    out = []
    for start in range(0, num_items, batch):
        idx = torch.arange(start, min(start + batch, num_items))
        out.append(model.item_embeddings(idx, items.genres[idx], items.year[idx]))
    return torch.cat(out).numpy()


@torch.inference_mode()
def user_embeddings(model: TwoTower, histories: np.ndarray, batch: int = 4096) -> np.ndarray:
    out = []
    for start in range(0, len(histories), batch):
        out.append(model.user_embeddings(torch.from_numpy(histories[start:start + batch])))
    return torch.cat(out).numpy()


@torch.inference_mode()
def rerank(ranker: SASRec, histories: np.ndarray, candidates: list[list[int]], batch: int = 1024):
    ranked = []
    for start in range(0, len(candidates), batch):
        cands = candidates[start:start + batch]
        width = max(len(c) for c in cands)
        padded = torch.zeros(len(cands), width, dtype=torch.long)
        for i, c in enumerate(cands):
            padded[i, : len(c)] = torch.tensor(c)
        scores = ranker.score(torch.from_numpy(histories[start:start + batch]), padded)
        scores = scores.masked_fill(padded == 0, float("-inf"))
        order = scores.argsort(dim=1, descending=True)
        for i, c in enumerate(cands):
            ranked.append([c[j] for j in order[i].tolist() if j < len(c)])
    return ranked


def popularity_ranking(items: ItemTable, users: EvalUsers, k: int) -> list[list[int]]:
    top = torch.argsort(items.popularity, descending=True).tolist()
    return [[i for i in top if i > 0 and i not in seen][:k] for seen in users.seen]


@torch.inference_mode()
def mf_ranking(mf: MatrixFactorization, users: EvalUsers, k: int) -> list[list[int]]:
    scores = mf.user(torch.from_numpy(users.user_idx)) @ mf.item.weight.T
    scores[:, 0] = float("-inf")
    out = []
    for row, seen in enumerate(users.seen):
        s = scores[row].clone()
        if seen:
            s[list(seen)] = float("-inf")
        out.append(torch.topk(s, k).indices.tolist())
    return out


def summarize(name: str, ranked: list[list[int]], users: EvalUsers, cfg: dict) -> dict:
    out = {}
    for k in cfg["eval"]["recall_k"]:
        vals = [recall_at_k(r, t, k) for r, t in zip(ranked, users.targets, strict=True)]
        out[f"recall@{k}"] = (bootstrap_ci(vals, cfg["eval"]["bootstrap_samples"]), vals)
    nk = cfg["eval"]["ndcg_k"]
    vals = [ndcg_at_k(r, t, nk) for r, t in zip(ranked, users.targets, strict=True)]
    out[f"ndcg@{nk}"] = (bootstrap_ci(vals, cfg["eval"]["bootstrap_samples"]), vals)
    for metric, ((mean, lo, hi), _) in out.items():
        print(f"{name:<12} {metric:<10} {mean:.4f}  [{lo:.4f}, {hi:.4f}]")
        mlflow.log_metric(f"{name}.{metric}", mean)
        mlflow.log_metric(f"{name}.{metric}.ci_low", lo)
        mlflow.log_metric(f"{name}.{metric}.ci_high", hi)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--max-users", type=int, default=0)
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    processed = cfg["data"]["processed_dir"]
    meta = load_meta(processed)
    art = Path(args.artifacts)
    K = cfg["eval"]["retrieve_k"]

    items = ItemTable(processed, meta["num_items"])
    users = EvalUsers(processed, args.split, meta["max_history"])
    if args.max_users:
        keep = slice(0, args.max_users)
        users.user_idx, users.history = users.user_idx[keep], users.history[keep]
        users.targets, users.seen = users.targets[keep], users.seen[keep]

    tt_cfg, sr_cfg = cfg["two_tower"], cfg["sasrec"]
    two_tower = TwoTower(meta["num_items"], meta["num_genres"], meta["max_history"],
                         tt_cfg["embed_dim"], tt_cfg["hidden_dim"], tt_cfg["temperature"])
    two_tower.load_state_dict(torch.load(art / "two_tower.pt", map_location="cpu"))
    two_tower.eval()
    ranker = SASRec(meta["num_items"], meta["max_history"], sr_cfg["embed_dim"],
                    sr_cfg["num_blocks"], sr_cfg["num_heads"], sr_cfg["dropout"])
    ranker.load_state_dict(torch.load(art / "sasrec.pt", map_location="cpu"))
    ranker.eval()

    item_emb = item_embeddings(two_tower, items, meta["num_items"])
    idx = faiss_index.build(item_emb, cfg["serving"]["faiss_index"])
    faiss_index.save(idx, art / "items.faiss")
    np.save(art / "item_embeddings.npy", item_emb)

    mlflow.set_experiment("movielens-eval")
    with mlflow.start_run(run_name=f"eval-{args.split}"):
        mlflow.log_param("users", len(users))
        mlflow.log_param("retrieve_k", K)

        candidates = faiss_index.search(idx, user_embeddings(two_tower, users.history), K, users.seen)
        retrieval = summarize("retrieval", candidates, users, cfg)
        final = summarize("two_stage", rerank(ranker, users.history, candidates), users, cfg)
        pop = summarize("popularity", popularity_ranking(items, users, K), users, cfg)

        results = {"retrieval": retrieval, "two_stage": final, "popularity": pop}
        if (art / "mf.pt").exists():
            mf = MatrixFactorization(meta["num_users"], meta["num_items"], cfg["mf"]["embed_dim"])
            mf.load_state_dict(torch.load(art / "mf.pt", map_location="cpu"))
            results["mf"] = summarize("mf", mf_ranking(mf, users, K), users, cfg)

        for base in ("mf", "popularity"):
            if base in results:
                for metric in final:
                    pval = paired_bootstrap_p(final[metric][1], results[base][1])
                    mlflow.log_metric(f"two_stage_vs_{base}.{metric}.p", pval)
                    print(f"two_stage vs {base:<10} {metric:<10} p={pval:.4f}")

        summary = {m: {name: r[m][0][0] for name, r in results.items()} for m in final}
        (art / f"eval_{args.split}.json").write_text(json.dumps(summary, indent=2))
        mlflow.log_artifact(str(art / f"eval_{args.split}.json"))


if __name__ == "__main__":
    main()
