"""Recommendation API.

    uvicorn serving.app:app --port 8080

POST /recommend  {"history": [movieId, ...], "k": 10}
  -> two-tower user embedding -> FAISS candidates -> SASRec ranking -> top k movies
"""
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from recsys import index as faiss_index
from recsys.data import ItemTable, load_meta, pad_left
from recsys.models.sasrec import SASRec
from recsys.models.two_tower import TwoTower

CONFIG = os.getenv("RECSYS_CONFIG", "configs/default.yaml")
state: dict = {}


def load_config(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


@asynccontextmanager
async def lifespan(_: FastAPI):
    cfg = load_config(CONFIG)
    art = Path(cfg["serving"]["artifacts_dir"])
    meta = load_meta(cfg["data"]["processed_dir"])
    tt, sr = cfg["two_tower"], cfg["sasrec"]

    two_tower = TwoTower(meta["num_items"], meta["num_genres"], meta["max_history"],
                         tt["embed_dim"], tt["hidden_dim"], tt["temperature"])
    two_tower.load_state_dict(torch.load(art / "two_tower.pt", map_location="cpu"))
    ranker = SASRec(meta["num_items"], meta["max_history"], sr["embed_dim"], sr["num_blocks"],
                    sr["num_heads"], sr["dropout"])
    ranker.load_state_dict(torch.load(art / "sasrec.pt", map_location="cpu"))

    state.update(
        cfg=cfg,
        meta=meta,
        users=two_tower.eval().users,
        ranker=ranker.eval(),
        index=faiss_index.load(art / "items.faiss"),
        items=ItemTable(cfg["data"]["processed_dir"], meta["num_items"]),
    )
    torch.set_num_threads(int(os.getenv("TORCH_THREADS", "4")))
    yield
    state.clear()


app = FastAPI(title="movie-recommender", lifespan=lifespan)


class RecommendRequest(BaseModel):
    history: list[int] = Field(..., description="MovieLens movieIds, oldest first")
    k: int = Field(10, ge=1, le=100)


class Movie(BaseModel):
    movie_id: int
    title: str
    score: float


class RecommendResponse(BaseModel):
    movies: list[Movie]
    candidates: int
    latency_ms: float


@app.get("/healthz")
def healthz():
    return {"ok": bool(state)}


@app.post("/recommend", response_model=RecommendResponse)
@torch.inference_mode()
def recommend(req: RecommendRequest):
    t0 = time.perf_counter()
    items: ItemTable = state["items"]
    hist = [items.idx_of_movie[m] for m in req.history if m in items.idx_of_movie]
    if not hist:
        raise HTTPException(400, "none of the movies in history are known")

    seq = torch.from_numpy(pad_left(hist, state["meta"]["max_history"])).unsqueeze(0)
    user_emb = state["users"](seq).numpy()
    k_retrieve = state["cfg"]["eval"]["retrieve_k"]
    cands = faiss_index.search(state["index"], user_emb, k_retrieve, [set(hist)])[0]

    scores = state["ranker"].score(seq, torch.tensor([cands]))[0]
    top = torch.topk(scores, min(req.k, len(cands)))
    movies = [
        Movie(movie_id=int(items.movie_id[cands[j]]), title=items.title.get(cands[j], ""), score=float(s))
        for s, j in zip(top.values.tolist(), top.indices.tolist(), strict=True)
    ]
    return RecommendResponse(movies=movies, candidates=len(cands),
                             latency_ms=round((time.perf_counter() - t0) * 1000, 2))
