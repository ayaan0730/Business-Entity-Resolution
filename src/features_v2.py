"""
features_v2.py - features added in V2, each justified by the Phase-1 error analysis.

  near-number   : house numbers are perturbed in the data (7507 vs 7508, 3573 vs 357, 00160 vs 160);
                  V1 only had equal / conflict. Adds min numeric gap, prefix/suffix containment and
                  min edit distance between the two number sets.        (10% of FN, 12% of FP)
  name shape    : first / last skeleton token equal, token containment (one name is a subset of
                  the other: "Pcs Institute" vs "Pcs Institute of Technology")
  blocking      : which generator proposed the pair (V1 inverted index / rare-token keys /
                  empty-address keys) and its score
  sibling (st.2): similarity of the candidate to the S1's best OTHER candidate (anchor). Matching
                  records of one entity resemble each other, which helps records whose own
                  address is missing                                    (11% of FN)
  source rank   : rank of the pair within its own source (S2 or S3) for that S1
"""
import numpy as np
import polars as pl
from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

REC = ["addr_nums_s", "name_skel", "name_core", "addr_norm"]


def _nums(col):
    return pl.col(col).str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.head(4)


def near_number(f: pl.DataFrame) -> pl.DataFrame:
    """f has rid1, rid2, addr_nums_s, addr_nums_s_b. Returns per-pair near-number features."""
    base = f.select("rid1", "rid2", _nums("addr_nums_s").alias("a"), _nums("addr_nums_s_b").alias("b")).with_row_index("i")
    x = base.select("i", "a", "b").explode("a").explode("b").drop_nulls(["a", "b"])
    if x.height:
        lev = process.cpdist(x["a"].to_list(), x["b"].to_list(), scorer=Levenshtein.distance, workers=-1)
        x = x.with_columns(
            lev=pl.Series(lev.astype(np.int16)),
            gap=(pl.col("a").cast(pl.Float64, strict=False) - pl.col("b").cast(pl.Float64, strict=False)).abs(),
            pre=(pl.col("a").str.starts_with(pl.col("b")) | pl.col("b").str.starts_with(pl.col("a")))
            & (pl.col("a").str.len_chars().clip(0, 9).cast(pl.Int8) >= 2) & (pl.col("b").str.len_chars() >= 2),
            suf=(pl.col("a").str.ends_with(pl.col("b")) | pl.col("b").str.ends_with(pl.col("a")))
            & (pl.col("a").str.len_chars() >= 2) & (pl.col("b").str.len_chars() >= 2),
        )
        agg = x.group_by("i").agg(nn_min_lev=pl.col("lev").min(), nn_min_gap=pl.col("gap").min(),
                                  nn_prefix=pl.col("pre").any(), nn_suffix=pl.col("suf").any())
    else:
        agg = pl.DataFrame(schema={"i": pl.UInt32, "nn_min_lev": pl.Int16, "nn_min_gap": pl.Float64,
                                   "nn_prefix": pl.Boolean, "nn_suffix": pl.Boolean})
    out = base.select("i").join(agg, on="i", how="left").sort("i")
    return out.select(
        pl.col("nn_min_lev").fill_null(-1).cast(pl.Float32),
        (pl.col("nn_min_gap") + 1).log().fill_null(-1).cast(pl.Float32).alias("nn_log_gap"),
        pl.col("nn_prefix").fill_null(False).cast(pl.Int8),
        pl.col("nn_suffix").fill_null(False).cast(pl.Int8))


def name_shape(f: pl.DataFrame) -> pl.DataFrame:
    a = pl.col("name_skel").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    b = pl.col("name_skel_b").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    inter = a.list.set_intersection(b).list.len()
    return f.select(
        (a.list.first() == b.list.first()).fill_null(False).cast(pl.Int8).alias("n_first_eq"),
        (a.list.last() == b.list.last()).fill_null(False).cast(pl.Int8).alias("n_last_eq"),
        ((inter == a.list.len()) | (inter == b.list.len())).fill_null(False).cast(pl.Int8).alias("n_contained"),
        (inter / pl.min_horizontal(a.list.len(), b.list.len()).clip(1, None)).cast(pl.Float32).alias("n_overlap_min"),
    )


def build_extra(pairs: pl.DataFrame, s1: pl.DataFrame, cand: pl.DataFrame) -> pl.DataFrame:
    """Per-pair V2 extras; pairs must carry rid1, rid2 (row order is preserved)."""
    a = s1.select(pl.col("rid").alias("rid1"), *REC)
    b = cand.select(pl.col("rid").alias("rid2"), *[pl.col(c).alias(c + "_b") for c in REC])
    f = pairs.select("rid1", "rid2").join(a, on="rid1", how="left", maintain_order="left").join(
        b, on="rid2", how="left", maintain_order="left")
    return pl.concat([pairs.select("rid1", "rid2"), near_number(f), name_shape(f)], how="horizontal")


def add_stage2_v2(f: pl.DataFrame, cand: pl.DataFrame, p: str = "p1") -> pl.DataFrame:
    """Sibling-support + within-source rank features on the pruned set."""
    x = pl.col(p)
    f = f.with_columns(
        s2_rank_src=x.rank("min", descending=True).over("rid1", "is_s3").cast(pl.Float32),
        s2_cnt_hi_src=(x > 0.5).cast(pl.Float32).sum().over("rid1", "is_s3"),
        _r=x.rank("ordinal", descending=True).over("rid1"))
    # anchor = best candidate of the S1; for the anchor itself, the second best
    top = f.filter(pl.col("_r") <= 2).select("rid1", "_r", pl.col("rid2").alias("anc"), pl.col(p).alias("anc_p"))
    a1 = top.filter(pl.col("_r") == 1).drop("_r").rename({"anc": "anc1", "anc_p": "anc1_p"})
    a2 = top.filter(pl.col("_r") == 2).drop("_r").rename({"anc": "anc2", "anc_p": "anc2_p"})
    f = f.join(a1, on="rid1", how="left").join(a2, on="rid1", how="left")
    f = f.with_columns(anc=pl.when(pl.col("_r") == 1).then(pl.col("anc2")).otherwise(pl.col("anc1")),
                       s2_anc_p=pl.when(pl.col("_r") == 1).then(pl.col("anc2_p")).otherwise(pl.col("anc1_p")).fill_null(0))
    c = cand.select(pl.col("rid").alias("rid2"), "name_core", "addr_norm")
    f = f.join(c, on="rid2", how="left").join(
        c.rename({"rid2": "anc", "name_core": "anc_name", "addr_norm": "anc_addr"}), on="anc", how="left")
    cp = lambda a, b, s: process.cpdist(f[a].fill_null("").to_list(), f[b].fill_null("").to_list(),
                                        scorer=s, workers=-1).astype(np.float32)
    has = f["anc"].is_not_null().to_numpy()
    sn = np.where(has, cp("name_core", "anc_name", fuzz.token_set_ratio), -1)
    sa = np.where(has & (f["addr_norm"].fill_null("") != "").to_numpy() & (f["anc_addr"].fill_null("") != "").to_numpy(),
                  cp("addr_norm", "anc_addr", fuzz.token_set_ratio), -1)
    f = f.with_columns(s2_sib_name=pl.Series(sn), s2_sib_addr=pl.Series(sa))
    return f.drop(["_r", "anc1", "anc1_p", "anc2", "anc2_p", "anc", "name_core", "addr_norm", "anc_name", "anc_addr"])
