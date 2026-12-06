"""Build training and evaluation data from MovieLens with PySpark.

Outputs (Parquet, under processed_dir):
  items/            item_idx, movieId, title, year, genre_ids, popularity
  train_examples/   user_idx, history (item_idx list), target, ts
  user_histories/   user_idx, history as of the validation cutoff
  val_targets/      user_idx, items positively rated in the validation window
  test_targets/     user_idx, items positively rated in the test window
  meta.json         vocabulary sizes and split timestamps

Splits are by time, not by user: everything before the validation cutoff is training
data, so no model ever sees an interaction from its own evaluation window.
"""
import argparse
import json
import math
from pathlib import Path

import yaml
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F


def build(cfg: dict) -> None:
    raw = Path(cfg["data"]["raw_dir"])
    out = Path(cfg["data"]["processed_dir"])
    max_hist = cfg["data"]["max_history"]

    spark = (
        SparkSession.builder.appName("movielens-features")
        .config("spark.sql.shuffle.partitions", "64")
        .getOrCreate()
    )

    ratings = (
        spark.read.csv(str(raw / "ratings.csv"), header=True, inferSchema=True)
        .where(F.col("rating") >= cfg["data"]["positive_rating"])
        .select("userId", "movieId", "timestamp")
    )
    movies = spark.read.csv(str(raw / "movies.csv"), header=True, inferSchema=True)

    t_val, t_test = ratings.approxQuantile(
        "timestamp", [cfg["data"]["val_quantile"], cfg["data"]["test_quantile"]], 0.0001
    )
    train = ratings.where(F.col("timestamp") < t_val)

    # ----- vocabularies: index 0 is reserved for padding -----
    item_ids = train.select("movieId").distinct()
    item_ids = item_ids.withColumn("item_idx", F.row_number().over(Window.orderBy("movieId")))
    user_ids = train.select("userId").distinct()
    user_ids = user_ids.withColumn("user_idx", F.row_number().over(Window.orderBy("userId")))

    genres = (
        movies.select("movieId", F.explode(F.split("genres", r"\|")).alias("genre"))
        .where(F.col("genre") != "(no genres listed)")
    )
    genre_vocab = genres.select("genre").distinct().orderBy("genre").collect()
    genre_index = {r["genre"]: i + 1 for i, r in enumerate(genre_vocab)}
    genre_map = F.create_map(*[x for g, i in genre_index.items() for x in (F.lit(g), F.lit(i))])

    # ----- item features -----
    half_life = cfg["data"]["popularity_half_life_days"] * 86400.0
    decay = F.exp(-math.log(2) * (F.lit(t_val) - F.col("timestamp")) / F.lit(half_life))
    popularity = train.groupBy("movieId").agg(F.sum(decay).alias("popularity"))

    items = (
        item_ids.join(movies, "movieId", "left")
        .join(genres.withColumn("gid", genre_map[F.col("genre")])
              .groupBy("movieId").agg(F.collect_list("gid").alias("genre_ids")), "movieId", "left")
        .join(popularity, "movieId", "left")
        .withColumn("year", F.regexp_extract("title", r"\((\d{4})\)\s*$", 1).cast("int"))
        .fillna({"popularity": 0.0, "year": 0})
        .select("item_idx", "movieId", "title", "year", "genre_ids", "popularity")
    )

    # ----- training examples: every positive with the items before it as history -----
    by_user = Window.partitionBy("userId").orderBy("timestamp")
    seq = (
        train.join(item_ids, "movieId").join(user_ids, "userId")
        .withColumn("pos", F.row_number().over(by_user))
        .withColumn("history", F.collect_list("item_idx").over(by_user.rowsBetween(-max_hist, -1)))
    )
    train_examples = (
        seq.where(F.size("history") > 0)
        .select("user_idx", "history", F.col("item_idx").alias("target"), F.col("timestamp").alias("ts"))
    )

    user_hist = (
        seq.groupBy("user_idx")
        .agg(F.sort_array(F.collect_list(F.struct("timestamp", "item_idx"))).alias("events"))
        .select(
            "user_idx",
            F.expr(f"slice(events.item_idx, greatest(size(events) - {max_hist} + 1, 1), {max_hist})")
            .alias("history"),
        )
    )

    def targets(lo: float, hi: float):
        return (
            ratings.where((F.col("timestamp") >= lo) & (F.col("timestamp") < hi))
            .join(item_ids, "movieId").join(user_ids, "userId")
            .groupBy("user_idx").agg(F.collect_set("item_idx").alias("targets"))
        )

    out.mkdir(parents=True, exist_ok=True)
    items.write.mode("overwrite").parquet(str(out / "items"))
    train_examples.repartition(64).write.mode("overwrite").parquet(str(out / "train_examples"))
    user_hist.write.mode("overwrite").parquet(str(out / "user_histories"))
    targets(t_val, t_test).write.mode("overwrite").parquet(str(out / "val_targets"))
    targets(t_test, float("inf")).write.mode("overwrite").parquet(str(out / "test_targets"))

    meta = {
        "num_items": item_ids.count() + 1,
        "num_users": user_ids.count() + 1,
        "num_genres": len(genre_index) + 1,
        "genres": genre_index,
        "t_val": t_val,
        "t_test": t_test,
        "max_history": max_hist,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "genres"}, indent=2))
    spark.stop()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()
    build(yaml.safe_load(Path(args.config).read_text()))


if __name__ == "__main__":
    main()
