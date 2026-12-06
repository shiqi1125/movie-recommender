"""Distributed training with Ray Train and PyTorch DDP.

    python -m recsys.train --model two_tower --workers 4 --gpu
    python -m recsys.train --model sasrec --workers 4 --gpu
    python -m recsys.train --model mf --workers 1

Each worker gets a shard of the data through a DistributedSampler (set up by
prepare_data_loader) and a DDP-wrapped model (prepare_model). Rank 0 logs to MLflow
and saves the checkpoint.
"""
import argparse
import os
import tempfile
from pathlib import Path

import mlflow
import ray
import ray.train
import ray.train.torch
import torch
import yaml
from ray.train import Checkpoint, RunConfig, ScalingConfig
from ray.train.torch import TorchTrainer
from torch.utils.data import DataLoader

from .data import InteractionDataset, ItemTable, RetrievalDataset, SequenceDataset, load_meta
from .losses import in_batch_softmax, sampled_softmax
from .models.mf import MatrixFactorization
from .models.sasrec import SASRec
from .models.two_tower import TwoTower


def build_model(name: str, cfg: dict, meta: dict) -> torch.nn.Module:
    if name == "two_tower":
        c = cfg["two_tower"]
        return TwoTower(meta["num_items"], meta["num_genres"], meta["max_history"],
                        c["embed_dim"], c["hidden_dim"], c["temperature"])
    if name == "sasrec":
        c = cfg["sasrec"]
        return SASRec(meta["num_items"], meta["max_history"], c["embed_dim"], c["num_blocks"],
                      c["num_heads"], c["dropout"])
    if name == "mf":
        return MatrixFactorization(meta["num_users"], meta["num_items"], cfg["mf"]["embed_dim"])
    raise ValueError(name)


def train_loop(config: dict) -> None:
    cfg, name = config["cfg"], config["model"]
    processed = config["processed"]
    meta = load_meta(processed)
    mcfg = cfg[name]
    rank = ray.train.get_context().get_world_rank()

    model = ray.train.torch.prepare_model(build_model(name, cfg, meta))
    device = ray.train.torch.get_device()
    optim = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"], weight_decay=mcfg.get("weight_decay", 0.0))

    if name == "two_tower":
        items = ItemTable(processed, meta["num_items"])
        genres, years = items.genres.to(device), items.year.to(device)
        logq = items.sampling_logq().to(device)
        ds = RetrievalDataset(processed, meta["max_history"])
    elif name == "sasrec":
        ds = SequenceDataset(processed, meta["max_history"], meta["num_items"], mcfg["num_negatives"])
    else:
        ds = InteractionDataset(processed)

    loader = ray.train.torch.prepare_data_loader(
        DataLoader(ds, batch_size=mcfg["batch_size"], shuffle=True, num_workers=4, drop_last=True)
    )

    if rank == 0:
        mlflow.set_experiment(f"movielens-{name}")
        mlflow.start_run()
        mlflow.log_params({f"{name}.{k}": v for k, v in mcfg.items()})
        mlflow.log_param("world_size", ray.train.get_context().get_world_size())

    step = 0
    for epoch in range(mcfg["epochs"]):
        if ray.train.get_context().get_world_size() > 1:
            loader.sampler.set_epoch(epoch)
        model.train()
        total, batches = 0.0, 0
        for batch in loader:
            if name == "two_tower":
                history, target = batch
                u, v = model(history, target, genres[target], years[target])
                loss = in_batch_softmax(u, v, target, logq, mcfg["temperature"])
            elif name == "sasrec":
                history, pos, neg = batch
                loss = sampled_softmax(model(history, pos, neg))
            else:
                users, target = batch
                neg = torch.randint(1, meta["num_items"], target.shape, device=target.device)
                pos_s, neg_s = model(users, target, neg)
                loss = MatrixFactorization.bpr_loss(pos_s, neg_s)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            total += loss.item()
            batches += 1
            step += 1
            if rank == 0 and step % 100 == 0:
                mlflow.log_metric("train_loss", loss.item(), step=step)

        metrics = {"epoch": epoch, "loss": total / max(batches, 1)}
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = None
            if rank == 0:
                state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
                torch.save(state, os.path.join(tmp, "model.pt"))
                checkpoint = Checkpoint.from_directory(tmp)
                mlflow.log_metric("epoch_loss", metrics["loss"], step=epoch)
            ray.train.report(metrics, checkpoint=checkpoint)

    if rank == 0:
        mlflow.end_run()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["two_tower", "sasrec", "mf"], required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--out", default="artifacts")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    processed = str(Path(cfg["data"]["processed_dir"]).resolve())

    ray.init(ignore_reinit_error=True)
    trainer = TorchTrainer(
        train_loop,
        train_loop_config={"cfg": cfg, "model": args.model, "processed": processed},
        scaling_config=ScalingConfig(num_workers=args.workers, use_gpu=args.gpu),
        run_config=RunConfig(name=f"train-{args.model}", storage_path=str(Path("ray_results").resolve())),
    )
    result = trainer.fit()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with result.checkpoint.as_directory() as d:
        state = torch.load(Path(d) / "model.pt", map_location="cpu")
    torch.save(state, out / f"{args.model}.pt")
    print(f"saved {out / f'{args.model}.pt'}  final loss {result.metrics['loss']:.4f}")


if __name__ == "__main__":
    main()
