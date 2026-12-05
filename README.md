# movie-recommender

A two-stage movie recommender on MovieLens-25M: a two-tower model retrieves a few hundred candidates from the full catalog, and a Transformer sequential model (SASRec) ranks them. The project covers the full path from raw ratings to an HTTP endpoint: Spark feature pipelines, distributed training with Ray and PyTorch DDP, offline evaluation against baselines, an approximate nearest-neighbor index, and a FastAPI service.

## Features

**Data pipeline (PySpark)**
- Ratings of 4 stars or more become positive interactions
- Time-based train / validation / test split over the whole dataset, so no model sees interactions from its own evaluation window
- Per-user watch histories, (history, next item) training examples, item metadata (genres, release year), and time-decayed item popularity
- Writes Parquet plus a `meta.json` with vocabulary sizes and split timestamps

**Models (PyTorch)**
- **Two-tower retrieval.** The item tower combines id, genre and year embeddings. The user tower encodes recent items with learned position weights, so it works for users who were not in the training data. Trained with in-batch softmax and logQ correction for popularity bias, masking accidental positives.
- **SASRec ranker.** A causal Transformer over the watch sequence, trained with sampled-softmax next-item prediction and used to re-score the retrieved candidates.
- **Baselines.** BPR matrix factorization and popularity.

**Training**
- Ray Train `TorchTrainer` with DDP across any number of workers, CPU or GPU
- MLflow tracking of parameters, losses and checkpoints from rank 0

**Evaluation**
- Recall@20/50/100 for retrieval and the full pipeline, NDCG@10 for the final ranking
- Already-watched items excluded from every candidate list
- Bootstrap confidence intervals over users, and paired bootstrap tests against each baseline
- Results logged to MLflow and saved as JSON

**Serving**
- FAISS HNSW inner-product index over item embeddings
- FastAPI `/recommend`: takes a list of watched movies, embeds the history, retrieves candidates, ranks them, and returns titles with scores and request latency

## Architecture

```
ratings.csv, movies.csv
        │  pipelines/features.py (PySpark)
        ▼
 Parquet: items, train_examples, user_histories, val/test targets
        │  recsys/train.py (Ray Train + DDP, MLflow)
        ▼
 two_tower.pt     sasrec.pt     mf.pt
        │  recsys/evaluate.py
        ▼
 items.faiss, item_embeddings.npy, eval_*.json
        │  serving/app.py (FastAPI)
        ▼
 history ──> user tower ──> FAISS top-200 ──> SASRec ──> top-k movies
```

## Layout

```
pipelines/      dataset download and Spark feature pipeline
recsys/
  data.py       datasets and item feature tables
  models/       two_tower.py, sasrec.py, mf.py
  losses.py     in-batch softmax with logQ correction, sampled softmax
  train.py      distributed training entry point
  evaluate.py   two-stage offline evaluation and baselines
  metrics.py    recall, NDCG, bootstrap intervals
  index.py      FAISS index build, save, search
serving/app.py  recommendation API
configs/        hyperparameters and paths
tests/          unit tests for metrics, models and losses
```

## Quick start

```bash
pip install -e ".[dev]"

python -m pipelines.download_movielens
python -m pipelines.features

python -m recsys.train --model two_tower --workers 4 --gpu
python -m recsys.train --model sasrec --workers 4 --gpu
python -m recsys.train --model mf

python -m recsys.evaluate --split val
python -m recsys.evaluate --split test

uvicorn serving.app:app --port 8080
```

```bash
curl -s localhost:8080/recommend -H 'content-type: application/json' \
  -d '{"history": [1, 260, 1196, 1210, 2571], "k": 5}'
```

Open the MLflow UI with `mlflow ui` to compare runs.

## Tests

```bash
pytest
```

CI runs lint and the unit tests on every push.
