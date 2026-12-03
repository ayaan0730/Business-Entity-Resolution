"""
blocking_v2.py - complementary candidate generators, unioned with V1's inverted index.

Phase-1 error analysis showed where V1 blocking loses true pairs:
  * combination keys used the FIRST N tokens, but sources reorder address components, so the
    same record produced different keys  -> F_rare: pairs of the RAREST tokens (order-invariant)
  * candidate records with an EMPTY address can only be reached through the name, and name
    pairs are often too common in the full pool -> F_empty: name keys indexed only over the
    empty-address sub-pool (much smaller df, so looser caps are affordable)
  * typos / concatenated or domain names / hashtags break token keys -> F_minhash: MinHash
    over character 4-grams of the raw compact name (no canonicalisation)

Every family is generic (country is an opaque label; nothing is US/India-specific), is built
chunk-by-chunk with hashed integer keys, df-capped per hash bucket and checkpointed exactly
like the V1 index, so memory stays bounded.
"""
import os
import time

import numpy as np
import polars as pl

N_BUCKETS = 8


# ------------------------------------------------------------------ token document frequency
def token_df(pool: pl.DataFrame) -> dict:
    """df of name / address skeleton tokens per country over the S2+S3 pool."""
    out = {}
    for col in ("name_skel", "addr_skel"):
        out[col] = (pool.select("country_key", pl.col(col).str.split(" ").alias("t")).explode("t")
                    .filter(pl.col("t").str.len_chars() >= 2)
                    .group_by("country_key", "t").agg(pl.len().alias("df")))
    return out


def rare_tokens(df: pl.DataFrame, col: str, tdf: pl.DataFrame, n: int, min_len: int) -> pl.DataFrame:
    """For each record: its n rarest tokens (unseen tokens count as rarest). Order-invariant."""
    x = (df.select("rid", "country_key", pl.col(col).str.split(" ").alias("t")).explode("t")
         .filter(pl.col("t").str.len_chars() >= min_len).unique(["rid", "t"])
         .join(tdf, on=["country_key", "t"], how="left").with_columns(pl.col("df").fill_null(0))
         .sort(["rid", "df", "t"]))
    return x.group_by("rid", maintain_order=True).head(n).group_by("rid").agg(pl.col("t"))


def _pairs(a: pl.DataFrame, b: pl.DataFrame, tag: str, same: bool, ctry: pl.DataFrame) -> pl.DataFrame:
    x = a.rename({"t": "x"}).join(b.rename({"t": "y"}), on="rid").explode("x").explode("y").drop_nulls(["x", "y"])
    if same:
        x = x.filter(pl.col("x") < pl.col("y"))
    return x.join(ctry, on="rid").select("rid", (pl.col("country_key") + tag + pl.col("x") + "|" + pl.col("y")).alias("k"))


# ------------------------------------------------------------------ key families
def keys_rare(df: pl.DataFrame, tdf: dict) -> pl.DataFrame:
    ctry = df.select("rid", "country_key")
    nm = rare_tokens(df, "name_skel", tdf["name_skel"], 3, 2)
    ad = rare_tokens(df, "addr_skel", tdf["addr_skel"], 4, 3)
    nu = (df.select("rid", pl.col("addr_nums_s").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
                    .list.unique().list.head(3).alias("t")))
    parts = [_pairs(nm, nm, ":Rnn:", True, ctry), _pairs(ad, ad, ":Raa:", True, ctry),
             _pairs(nu, ad, ":R#a:", False, ctry), _pairs(nm, nu, ":Rn#:", False, ctry),
             _pairs(nm, ad, ":Rna:", False, ctry)]
    return pl.concat(parts)


def keys_empty(df: pl.DataFrame, tdf: dict, is_pool: bool) -> pl.DataFrame:
    """Name keys; the pool side only emits them for empty-address records."""
    if is_pool:
        df = df.filter(pl.col("addr_norm") == "")
    ctry = df.select("rid", "country_key")
    nm = rare_tokens(df, "name_skel", tdf["name_skel"], 4, 2)
    single = nm.explode("t").drop_nulls("t").join(ctry, on="rid").select(
        "rid", (pl.col("country_key") + ":E1:" + pl.col("t")).alias("k"))
    comp = df.filter(pl.col("name_compact").str.len_chars() >= 4).select(
        "rid", (pl.col("country_key") + ":Ec:" + pl.col("name_compact")).alias("k"))
    return pl.concat([_pairs(nm, nm, ":Enn:", True, ctry), single, comp])


def raw_compact(df: pl.DataFrame) -> pl.Expr:
    return pl.col("name_norm").str.replace_all(r"[^a-z0-9]", "")


def keys_minhash(df: pl.DataFrame, n_hash: int = 6, q: int = 4) -> pl.DataFrame:
    """MinHash over char q-grams of the compact (un-canonicalised) name; one key per hash fn."""
    x = df.select("rid", "country_key", raw_compact(df).alias("c")).filter(pl.col("c").str.len_chars() >= q + 2)
    grams = (x.with_columns(pl.int_ranges(0, pl.col("c").str.len_chars() - q + 1).alias("i")).explode("i")
             .select("rid", "country_key", pl.col("c").str.slice(pl.col("i"), q).alias("g")))
    outs = []
    for s in range(n_hash):
        m = grams.with_columns(h=pl.col("g").hash(1000 + s)).sort("h").group_by("rid").agg(
            pl.col("g").first(), pl.col("country_key").first())
        outs.append(m.select("rid", (pl.col("country_key") + f":M{s}:" + pl.col("g")).alias("k")))
    return pl.concat(outs)


# ------------------------------------------------------------------ generic index / query
def build_index(pool: pl.DataFrame, keys_fn, cache_dir: str, max_df: int, rec_chunk=1_000_000, log=print):
    os.makedirs(cache_dir, exist_ok=True)
    final = os.path.join(cache_dir, "postings.parquet")
    if os.path.exists(final):
        return pl.read_parquet(final)
    t0 = time.time()
    kd = os.path.join(cache_dir, "keys"); os.makedirs(kd, exist_ok=True)
    npool = pool.group_by("country_key").agg(pl.len().alias("n"))
    for st in range(0, pool.height, rec_chunk):
        p = os.path.join(kd, f"k_{st // rec_chunk:04d}.parquet")
        if os.path.exists(p):
            continue
        ch = pool.slice(st, rec_chunk)
        k = keys_fn(ch).with_columns(h=pl.col("k").hash(7)).unique(["rid", "h"])
        k = k.join(ch.select("rid", "country_key"), on="rid").select("rid", "h", "country_key")
        k.write_parquet(p)
    files = sorted(os.path.join(kd, f) for f in os.listdir(kd))
    outs = []
    for b in range(N_BUCKETS):
        kb = pl.scan_parquet(files).filter((pl.col("h") % N_BUCKETS) == b).collect()
        st = (kb.group_by("h").agg(pl.len().alias("df"), pl.col("country_key").first())
              .filter(pl.col("df") <= max_df).join(npool, on="country_key")
              .select("h", w=(pl.col("n") / pl.col("df")).log().cast(pl.Float32)))
        outs.append(kb.join(st, on="h").select("rid", "h", "w"))
    post = pl.concat(outs)
    post.write_parquet(final)
    log(f"    index {os.path.basename(cache_dir)}: postings={post.height:,} {time.time() - t0:.0f}s")
    return post


def query(s1: pl.DataFrame, post: pl.DataFrame, keys_fn, k: int, chunk: int = 50_000) -> pl.DataFrame:
    out = []
    p2 = post.rename({"rid": "rid2"})
    for st in range(0, s1.height, chunk):
        ch = s1.slice(st, chunk)
        q = keys_fn(ch).with_columns(h=pl.col("k").hash(7)).select(pl.col("rid").alias("rid1"), "h").unique()
        pr = q.join(p2, on="h").group_by("rid1", "rid2").agg(score=pl.col("w").sum())
        out.append(pr.filter(pl.col("score").rank("ordinal", descending=True).over("rid1") <= k))
    return pl.concat(out)
