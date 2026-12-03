"""
features.py - language-agnostic pair features (similarities / agreements only).

No country one-hot or country-specific branch, so a model trained on US + India transfers to
France (unseen in training). String similarities come from RapidFuzz (MIT) `cpdist`, which is
vectorised C++ and multi-threaded, so tens of millions of pairs are feasible on a laptop CPU.

Groups
  BLOCK    blocking score parts (name / address / cross idf mass, #shared keys)
  NAME     ratio / partial / token-sort / token-set / Jaro-Winkler on the core name, skeleton,
           compact form; exact-equality flags; legal-form agreement; length difference
  ADDRESS  fuzzy ratios on full address, words and skeleton; number-set Jaccard, first
           number equal / conflict, postal equal / conflict; empty flags
  CONTEXT  how the pair ranks among its S1's candidates and among all S1s competing for the
           same S2/S3 record (Source 1 is deduplicated and in train no S2/S3 id is ever
           matched to two S1s)
"""
import numpy as np
import polars as pl
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler

REC_COLS = ["name_core", "name_sorted", "name_compact", "name_skel", "name_skel_sorted",
            "name_legal", "addr_norm", "addr_words_s", "addr_nums_s", "addr_first_num",
            "addr_postal", "addr_skel", "country_key"]


def _cp(a, b, scorer):
    return process.cpdist(a, b, scorer=scorer, workers=-1, dtype=np.float32).astype(np.float32)


def attach(pairs: pl.DataFrame, s1: pl.DataFrame, cand: pl.DataFrame) -> pl.DataFrame:
    a = s1.select(pl.col("rid").alias("rid1"), *REC_COLS)
    b = cand.select(pl.col("rid").alias("rid2"), pl.col("entity_id").str.starts_with("S3").alias("is_s3"),
                    *[pl.col(c).alias(c + "_b") for c in REC_COLS])
    return pairs.join(a, on="rid1", how="left").join(b, on="rid2", how="left")


def _set_stats(f: pl.DataFrame, a: str, b: str, prefix: str) -> pl.DataFrame:
    """Jaccard, |A & B| and conflict (both non-empty, disjoint) of space-separated token sets."""
    la = pl.col(a).str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique()
    lb = pl.col(b).str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique()
    x = f.select(inter=la.list.set_intersection(lb).list.len(),
                 uni=la.list.set_union(lb).list.len(),
                 na=la.list.len(), nb=lb.list.len())
    return x.select(
        (pl.col("inter") / pl.col("uni").clip(1, None)).cast(pl.Float32).alias(prefix + "_jac"),
        pl.col("inter").cast(pl.Float32).alias(prefix + "_inter"),
        ((pl.col("inter") == 0) & (pl.col("na") > 0) & (pl.col("nb") > 0)).cast(pl.Float32).alias(prefix + "_conf"))


def build(pairs: pl.DataFrame, s1: pl.DataFrame, cand: pl.DataFrame) -> pl.DataFrame:
    f = attach(pairs, s1, cand)
    col = lambda c: f.get_column(c).to_list()
    out = {}
    na, nb = col("name_core"), col("name_core_b")
    out["n_ratio"] = _cp(na, nb, fuzz.ratio)
    out["n_partial"] = _cp(na, nb, fuzz.partial_ratio)
    out["n_tsort"] = _cp(na, nb, fuzz.token_sort_ratio)
    out["n_tset"] = _cp(na, nb, fuzz.token_set_ratio)
    out["n_jw"] = _cp(na, nb, JaroWinkler.normalized_similarity)
    out["n_skel_ratio"] = _cp(col("name_skel_sorted"), col("name_skel_sorted_b"), fuzz.ratio)
    out["n_skel_tset"] = _cp(col("name_skel"), col("name_skel_b"), fuzz.token_set_ratio)
    out["n_skel_partial"] = _cp(col("name_skel"), col("name_skel_b"), fuzz.partial_ratio)
    out["n_compact_ratio"] = _cp(col("name_compact"), col("name_compact_b"), fuzz.ratio)
    out["n_compact_partial"] = _cp(col("name_compact"), col("name_compact_b"), fuzz.partial_ratio)

    aa, ab = col("addr_norm"), col("addr_norm_b")
    out["a_ratio"] = _cp(aa, ab, fuzz.ratio)
    out["a_tset"] = _cp(aa, ab, fuzz.token_set_ratio)
    out["a_tsort"] = _cp(aa, ab, fuzz.token_sort_ratio)
    out["a_partial"] = _cp(aa, ab, fuzz.partial_ratio)
    out["a_words_tset"] = _cp(col("addr_words_s"), col("addr_words_s_b"), fuzz.token_set_ratio)
    out["a_skel_tset"] = _cp(col("addr_skel"), col("addr_skel_b"), fuzz.token_set_ratio)

    feats = f.select("rid1", "rid2", "bs", "bs_name", "bs_addr", "bs_cross", "bs_nkeys",
                     pl.col("is_s3").cast(pl.Int8)).with_columns(
        [pl.Series(k, v) for k, v in out.items()])
    feats = pl.concat([feats, _set_stats(f, "name_skel", "name_skel_b", "n_skel"),
                       _set_stats(f, "addr_nums_s", "addr_nums_s_b", "a_num"),
                       _set_stats(f, "addr_skel", "addr_skel_b", "a_skel").drop("a_skel_conf")],
                      how="horizontal")
    feats = feats.with_columns(
        n_exact=(f["name_core"] == f["name_core_b"]).cast(pl.Int8),
        n_sorted_eq=(f["name_sorted"] == f["name_sorted_b"]).cast(pl.Int8),
        n_skel_eq=(f["name_skel_sorted"] == f["name_skel_sorted_b"]).cast(pl.Int8),
        n_legal_both=((f["name_legal"] != "") & (f["name_legal_b"] != "")).cast(pl.Int8),
        n_legal_eq=((f["name_legal"] == f["name_legal_b"]) & (f["name_legal"] != "")).cast(pl.Int8),
        n_len_a=f["name_core"].str.len_chars().cast(pl.Int16),
        n_len_b=f["name_core_b"].str.len_chars().cast(pl.Int16),
        n_ntok_a=f["name_skel"].str.count_matches(" ").cast(pl.Int16) + 1,
        n_ntok_b=f["name_skel_b"].str.count_matches(" ").cast(pl.Int16) + 1,
        a_empty_b=(f["addr_norm_b"] == "").cast(pl.Int8),
        a_len_a=f["addr_norm"].str.len_chars().cast(pl.Int16),
        a_len_b=f["addr_norm_b"].str.len_chars().cast(pl.Int16),
        a_first_eq=((f["addr_first_num"] == f["addr_first_num_b"]) & (f["addr_first_num"] != "")).cast(pl.Int8),
        a_first_conf=((f["addr_first_num"] != f["addr_first_num_b"]) & (f["addr_first_num"] != "")
                      & (f["addr_first_num_b"] != "")).cast(pl.Int8),
        a_postal_eq=((f["addr_postal"] == f["addr_postal_b"]) & (f["addr_postal"] != "")).cast(pl.Int8),
        a_postal_conf=((f["addr_postal"] != f["addr_postal_b"]) & (f["addr_postal"] != "")
                       & (f["addr_postal_b"] != "")).cast(pl.Int8),
        a_nnum_b=f["addr_nums_s_b"].str.count_matches(r"\d+").cast(pl.Int16),
    )
    return feats  # context (cross-S1) columns are added globally by add_context


CONTEXT_INPUTS = ["rid1", "rid2", "bs", "n_tset", "a_tset"]


def add_context(f: pl.DataFrame) -> pl.DataFrame:
    """Needs the COMPLETE candidate set of every S1 and every record; only uses CONTEXT_INPUTS."""
    s = pl.col("bs")
    f = f.with_columns(
        c_rank_s1=s.rank("min", descending=True).over("rid1").cast(pl.Float32),
        c_gap_s1=(s.max().over("rid1") - s),
        c_rel_s1=(s / s.max().over("rid1")),
        c_n_s1=pl.len().over("rid1").cast(pl.Float32),
        c_rank_c=s.rank("min", descending=True).over("rid2").cast(pl.Float32),
        c_gap_c=(s.max().over("rid2") - s),
        c_n_c=pl.len().over("rid2").cast(pl.Float32),
        c_tset_rank_s1=pl.col("n_tset").rank("min", descending=True).over("rid1").cast(pl.Float32),
        c_atset_rank_s1=pl.col("a_tset").rank("min", descending=True).over("rid1").cast(pl.Float32),
        c_tset_gap_c=(pl.col("n_tset").max().over("rid2") - pl.col("n_tset")),
    )
    return f


def add_stage2(f: pl.DataFrame, p: str = "p1") -> pl.DataFrame:
    """Collective features from stage-1 probabilities (built out-of-fold on train)."""
    x = pl.col(p)
    f = f.with_columns(
        s2_rank_s1=x.rank("min", descending=True).over("rid1").cast(pl.Float32),
        s2_rel_s1=x / (x.max().over("rid1") + 1e-9),
        s2_sum_s1=x.sum().over("rid1"),
        s2_cnt_hi_s1=(x > 0.5).cast(pl.Float32).sum().over("rid1"),
        s2_rank_c=x.rank("min", descending=True).over("rid2").cast(pl.Float32),
        s2_max_c=x.max().over("rid2"),
        s2_sum_c=x.sum().over("rid2"),
    )
    # margin vs best competing S1 for this record
    second = pl.when(pl.col("s2_rank_c") > 1).then(x).otherwise(None).max().over("rid2").fill_null(0.0)
    second1 = pl.when(pl.col("s2_rank_s1") > 1).then(x).otherwise(None).max().over("rid1").fill_null(0.0)
    f = f.with_columns(
        s2_margin_c=pl.when(pl.col("s2_rank_c") == 1).then(x - second).otherwise(x - pl.col("s2_max_c")),
        s2_second_s1=second1)
    return f


NON_FEATURES = {"rid1", "rid2", "y", "p1", "p2", "fold"}


def feature_columns(f: pl.DataFrame, stage2: bool = False):
    cols = [c for c in f.columns if c not in NON_FEATURES]
    return cols if stage2 else [c for c in cols if not c.startswith("s2_")]
