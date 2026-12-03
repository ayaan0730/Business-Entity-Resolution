"""
blocking.py - scalable candidate generation with an IDF-weighted inverted index.

Never compares all S1 x (S2+S3). Each record emits a small set of hashed keys, always scoped
to its country label (open set; France is just another label):

    n:<skeleton name token>      phonetic name tokens (typo / transliteration robust)
    c:<compact name>             whole name without spaces (catches "worksmadhur.com")
    a:<skeleton address word>    address words
    #:<number>                   house / plot / street numbers (leading zeros stripped)

Keys whose document frequency in the S2+S3 pool exceeds MAX_DF are dropped (they carry
almost no identity information and would explode the join). Every surviving key has weight
idf = ln(N_pool / df). A pair's blocking score is the sum of the weights of shared keys,
split into a name part and an address part. This is exactly a sparse TF-IDF dot product,
computed as a hash join -> group-by, chunked over S1 so memory stays bounded. At billions of
records the same key->posting-list structure is served by a distributed inverted index.

Output per S1: the top-K candidates by blocking score (plus the two partial scores).
"""
import os
import time

import numpy as np
import polars as pl

MAX_DF_SINGLE = 300
MAX_DF_PAIR = 2000


def _toks(col, min_len, max_n):
    return (pl.col(col).str.split(" ").list.eval(
        pl.element().filter(pl.element().str.len_chars() >= min_len))
        .list.unique(maintain_order=True).list.head(max_n))


def _explode_pairs(df, a, b, rid_col, same):
    """Explode the cross product of two token lists into 'x|y' keys (unordered if same list)."""
    x = (df.select(pl.col(rid_col).alias("rid"), "country_key", a.alias("x"), b.alias("y"))
         .explode("x").explode("y").drop_nulls(["x", "y"]))
    if same:
        x = x.filter(pl.col("x") < pl.col("y"))
    return x.select("rid", "country_key", (pl.col("x") + "|" + pl.col("y")).alias("k"))


def record_keys(df: pl.DataFrame, rid_col: str = "rid") -> pl.DataFrame:
    """Explode a normalised frame into (rid, h, kind, single) rows.

    kind: 0 = name evidence, 1 = address evidence, 2 = name x address evidence.
    single: 1 for single-token keys (tight df cap), 0 for combination keys.

    Single tokens are often too common (the pool has ~10M records built from a finite
    vocabulary), so identity lives in COMBINATIONS: name-token pairs, number x street-word,
    street-word pairs, name-token x number and name-token x street-word. Combination keys are
    rare (high idf), which also keeps posting lists short."""
    name = _toks("name_skel", 2, 5)
    addr = _toks("addr_skel", 3, 5)
    nums = _toks("addr_nums_s", 1, 2)
    name3 = _toks("name_skel", 3, 3)
    addr3 = _toks("addr_skel", 4, 3)
    parts = []

    def emit(x, tag, kind, single):
        parts.append(x.select("rid", (pl.col("country_key") + tag + pl.col("k")).alias("k"),
                              pl.lit(kind, pl.Int8).alias("kind"), pl.lit(single, pl.Int8).alias("single")))

    for tag, expr, kind in ((":n:", name, 0), (":a:", addr, 1), (":#:", nums, 1)):
        emit(df.select(pl.col(rid_col).alias("rid"), "country_key", expr.alias("k"))
             .explode("k").drop_nulls("k"), tag, kind, 1)
    for tag, a, b, same, kind in ((":nn:", name, name, True, 0), (":#a:", nums, addr, False, 1),
                                  (":aa:", addr3, addr3, True, 1), (":n#:", name, nums, False, 2),
                                  (":na:", name3, addr3, False, 2)):
        emit(_explode_pairs(df, a, b, rid_col, same), tag, kind, 0)
    comp = df.filter(pl.col("name_compact").str.len_chars() >= 4).select(
        pl.col(rid_col).alias("rid"), "country_key", pl.col("name_compact").alias("k"))
    emit(comp, ":c:", 0, 0)
    out = pl.concat(parts)
    return out.with_columns(h=pl.col("k").hash(7)).select("rid", "h", "kind", "single")


def _parts(d):
    return sorted(os.path.join(d, x) for x in os.listdir(d) if x.endswith(".parquet"))


def candidate_index(cand: pl.DataFrame, cache_dir: str, max_df_single: int = MAX_DF_SINGLE,
                    max_df_pair: int = MAX_DF_PAIR, rec_chunk: int = 1_000_000, n_buckets: int = 8,
                    log=print) -> pl.DataFrame:
    """Posting lists (rid, h, kind, w) for the S2+S3 pool; idf computed per country pool.

    Memory-bounded and checkpointed (the one-shot version peaked at ~50 GB committed):
      1. keys are generated per 1M-record chunk, strings are hashed immediately and only
         (rid, h, kind, single, country code) integers are written to parquet;
      2. document frequencies and the df-cap filter are computed per hash bucket
         (h % n_buckets), so no step ever holds more than ~1/n_buckets of the key table.
    Same keys, same caps, same weights as before -> identical postings."""
    os.makedirs(cache_dir, exist_ok=True)
    final = os.path.join(cache_dir, "postings.parquet")
    if os.path.exists(final):
        log(f"  [index] cached {final}")
        return pl.read_parquet(final)
    t0 = time.time()
    keys_dir = os.path.join(cache_dir, "keys"); os.makedirs(keys_dir, exist_ok=True)
    countries = sorted(cand["country_key"].unique().to_list())
    code = {c: i for i, c in enumerate(countries)}
    n_pool = (cand.group_by("country_key").agg(pl.len().alias("n"))
              .with_columns(ctry=pl.col("country_key").replace_strict(code, return_dtype=pl.Int8)))
    for st in range(0, cand.height, rec_chunk):
        path = os.path.join(keys_dir, f"keys_{st // rec_chunk:04d}.parquet")
        if os.path.exists(path):
            continue
        ch = cand.slice(st, rec_chunk)
        k = (record_keys(ch).unique(["rid", "h"])
             .join(ch.select("rid", pl.col("country_key").replace_strict(code, return_dtype=pl.Int8).alias("ctry")),
                   on="rid"))
        k.write_parquet(path)
        log(f"  [index] keys {min(st + rec_chunk, cand.height):>10,}/{cand.height:,} rows={k.height:,} {time.time() - t0:.0f}s")
    post_dir = os.path.join(cache_dir, "post"); os.makedirs(post_dir, exist_ok=True)
    files = _parts(keys_dir)
    for b in range(n_buckets):
        path = os.path.join(post_dir, f"post_{b:02d}.parquet")
        if os.path.exists(path):
            continue
        kb = pl.scan_parquet(files).filter((pl.col("h") % n_buckets) == b).collect()
        stats = (kb.group_by("h").agg(pl.len().alias("df"), pl.col("ctry").first(), pl.col("single").first())
                 .filter(pl.when(pl.col("single") == 1).then(pl.col("df") <= max_df_single)
                         .otherwise(pl.col("df") <= max_df_pair))
                 .join(n_pool.select("ctry", "n"), on="ctry")
                 .select("h", w=(pl.col("n") / pl.col("df")).log().cast(pl.Float32)))
        kb.join(stats, on="h").select("rid", "h", "kind", "w").write_parquet(path)
        del kb, stats
        log(f"  [index] bucket {b + 1}/{n_buckets} {time.time() - t0:.0f}s")
    post = pl.read_parquet(_parts(post_dir))
    post.write_parquet(final)
    log(f"  [index] postings={post.height:,} {time.time() - t0:.0f}s")
    return post


def generate(s1: pl.DataFrame, postings: pl.DataFrame, k: int, cache_dir: str, chunk: int = 50_000,
             log=print) -> pl.DataFrame:
    """Top-k candidates per S1 by summed idf of shared keys.

    S1 keys are built per chunk and every chunk's result is checkpointed to parquet, so a
    crash resumes from the last finished chunk. Returns rid1, rid2, bs_name, bs_addr, bs_cross,
    bs_nkeys, bs."""
    os.makedirs(cache_dir, exist_ok=True)
    t0 = time.time()
    post = postings.rename({"rid": "rid2"})
    n = s1.height
    for i, st in enumerate(range(0, n, chunk)):
        path = os.path.join(cache_dir, f"block_{i:04d}.parquet")
        if os.path.exists(path):
            continue
        q = record_keys(s1.slice(st, chunk)).unique(["rid", "h"]).rename({"rid": "rid1"}).drop("single")
        pairs = (q.join(post, on=["h", "kind"])
                 .group_by("rid1", "rid2")
                 .agg(bs_name=pl.col("w").filter(pl.col("kind") == 0).sum(),
                      bs_addr=pl.col("w").filter(pl.col("kind") == 1).sum(),
                      bs_cross=pl.col("w").filter(pl.col("kind") == 2).sum(),
                      bs_nkeys=pl.len().cast(pl.Int16))
                 .with_columns(bs=pl.col("bs_name") + pl.col("bs_addr") + pl.col("bs_cross")))
        top = (pairs.with_columns(r=pl.col("bs").rank("ordinal", descending=True).over("rid1"))
               .filter(pl.col("r") <= k).drop("r"))
        top.write_parquet(path)
        log(f"  [block] {min(st + chunk, n):>9,}/{n:,} pairs_raw={pairs.height:>11,} "
            f"kept={top.height:>10,} {time.time() - t0:.0f}s")
        del pairs, top, q
    return pl.read_parquet(_parts(cache_dir))
