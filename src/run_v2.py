"""
run_v2.py - V2 pipeline. V1 artifacts are READ-ONLY inputs (normalised parquet, V1 index and
V1 blocking caches); everything V2 writes goes to --v2-dir.

    candidates = V1 inverted index top-30  ∪  rare-token keys top-20  ∪  empty-address keys top-5
    features   = V1 features + V2 extras (near-number, name shape, generator scores, combined context)
    stage 1    = LightGBM, OOF on the SAME 500k S1 / same folds as V1 (direct comparison)
    prune      = p1 >= 0.02, top-12 per S1           -> candidate_pairs.tsv
    stage 2    = LightGBM + collective + sibling-support + within-source rank features
    decide     = threshold / relative / one-owner grid on exact macro-F0.5

    python run_v2.py train   --v1-dir <V1 art> --v2-dir <V2 art> --data-dir dataset
    python run_v2.py predict --v1-dir <V1 art> --v2-dir <V2 art> --data-dir dataset --out-dir <out>
"""
import argparse
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(__file__))
import blocking_v2 as B  # noqa: E402
from features import add_context, add_stage2, build, feature_columns  # noqa: E402
from features_v2 import add_stage2_v2, build_extra  # noqa: E402
from metrics import decision_mask, f05_entity, macro_from_mask, tune  # noqa: E402
from run_pipeline import _mem, dense, label, load, write_outputs  # noqa: E402

CFG = dict(k_v1=30, k_rare=20, k_empty=5, prune_p=0.02, prune_k=12, train_s1=500_000, n_folds=4, seed=42)
LGB = dict(objective="binary", learning_rate=0.15, num_leaves=127, min_data_in_leaf=50,
           feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
           max_bin=255, verbose=-1, seed=42, num_threads=12)
T0 = time.time()


def log(*a):
    ws, pk = _mem()
    print(f"[{time.time() - T0:7.0f}s ram={ws:4.1f}G peak={pk:4.1f}G]", *a, flush=True)


# ------------------------------------------------------------------ candidates
def family_query(s1, post, q_fn, k, cache_dir, chunk=50_000):
    os.makedirs(cache_dir, exist_ok=True)
    for i, st in enumerate(range(0, s1.height, chunk)):
        p = os.path.join(cache_dir, f"q_{i:04d}.parquet")
        if not os.path.exists(p):
            B.query(s1.slice(st, chunk), post, q_fn, k, chunk).write_parquet(p)
    return pl.read_parquet(os.path.join(cache_dir, "*.parquet"))


def candidates_v2(split, s1, pool, a, tdf, v1_block_dir):
    path = f"{a.v2_dir}/{split}_cands.parquet"
    if os.path.exists(path):
        return pl.read_parquet(path)
    v1 = (pl.read_parquet(os.path.join(v1_block_dir, "*.parquet"))
          .filter(pl.col("rid1").is_in(s1["rid"].implode()))
          .filter(pl.col("bs").rank("ordinal", descending=True).over("rid1") <= CFG["k_v1"])
          .with_columns(in_v1=pl.lit(1, pl.Int8)))
    fams = {"rare": (lambda d: B.keys_rare(d, tdf), lambda d: B.keys_rare(d, tdf), 2000, CFG["k_rare"]),
            "empty": (lambda d: B.keys_empty(d, tdf, True), lambda d: B.keys_empty(d, tdf, False), 3000, CFG["k_empty"])}
    c = v1
    for name, (pf, qf, cap, k) in fams.items():
        idx_dir = (f"{a.idx_dir}/{split}_idx_{name}" if split == "test"
                   else f"{a.idx_dir}/idx_{'B_rare' if name == 'rare' else 'C_empty'}")
        post = B.build_index(pool, pf, idx_dir, cap, log=log)
        q = family_query(s1, post, qf, k, f"{a.v2_dir}/{split}_q_{name}").rename({"score": f"sc_{name}"})
        del post
        c = c.join(q, on=["rid1", "rid2"], how="full", coalesce=True)
        log(f"  + {name}: union pairs={c.height:,} ({c.height / s1.height:.1f}/S1)")
    c = c.with_columns([pl.col(x).fill_null(0) for x in ("bs", "bs_name", "bs_addr", "bs_cross", "bs_nkeys",
                                                         "in_v1", "sc_rare", "sc_empty")])
    c.write_parquet(path)
    return c


def token_df(pool, a, split):
    p = f"{a.idx_dir}/token_df" if split == "train" else f"{a.idx_dir}/test_token_df"
    if not os.path.exists(p + "_name.parquet"):
        t = B.token_df(pool)
        t["name_skel"].write_parquet(p + "_name.parquet"); t["addr_skel"].write_parquet(p + "_addr.parquet")
    return {"name_skel": pl.read_parquet(p + "_name.parquet"), "addr_skel": pl.read_parquet(p + "_addr.parquet")}


# ------------------------------------------------------------------ features
CTX2 = ["rid1", "rid2", "bs", "n_tset", "a_tset", "bs_comb"]


def features_v2(pairs, s1, pool, cache_dir, step=3_000_000):
    fdir = os.path.join(cache_dir, "feat"); os.makedirs(fdir, exist_ok=True)
    pairs = pairs.sort("rid1", "rid2")
    fam = pairs.select("rid1", "rid2", "in_v1", "sc_rare", "sc_empty")
    files = []
    for i, st in enumerate(range(0, pairs.height, step)):
        p = os.path.join(fdir, f"feat_{i:04d}.parquet"); files.append(p)
        if os.path.exists(p):
            continue
        ch = pairs.slice(st, step)
        f = build(ch, s1, pool).join(build_extra(ch, s1, pool), on=["rid1", "rid2"]).join(fam, on=["rid1", "rid2"])
        f.with_columns(bs_comb=pl.col("bs") + pl.col("sc_rare") + pl.col("sc_empty")).write_parquet(p)
        log(f"  features {min(st + step, pairs.height):,}/{pairs.height:,}")
    cpath = os.path.join(cache_dir, "context.parquet")
    if not os.path.exists(cpath):
        slim = pl.scan_parquet(files).select(CTX2).collect()
        ctx = add_context(slim.drop("bs_comb")).drop(["bs", "n_tset", "a_tset"])
        s = pl.col("bs_comb")
        ctx2 = slim.select("rid1", "rid2",
                           c_comb_rank_s1=s.rank("min", descending=True).over("rid1").cast(pl.Float32),
                           c_comb_rel_s1=s / s.max().over("rid1"),
                           c_comb_rank_c=s.rank("min", descending=True).over("rid2").cast(pl.Float32),
                           c_comb_gap_c=s.max().over("rid2") - s)
        ctx.join(ctx2, on=["rid1", "rid2"]).write_parquet(cpath)
        del slim, ctx, ctx2
        log("  context done")
    return files, pl.read_parquet(cpath)


# ------------------------------------------------------------------ model
def fit_oof(X, y, groups, n_folds, rounds=3000):
    oof = np.zeros(len(y), np.float32); iters = []
    fold = groups % n_folds
    for k in range(n_folds):
        tr, va = fold != k, fold == k
        m = lgb.train(LGB, lgb.Dataset(X[tr], y[tr]), rounds, valid_sets=[lgb.Dataset(X[va], y[va])],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[va] = m.predict(X[va], num_iteration=m.best_iteration); iters.append(m.best_iteration)
        log(f"    fold {k}: iters={m.best_iteration}")
    return oof, int(np.mean(iters) * 1.1) + 1


def prune(f):
    r = pl.col("p1").rank("ordinal", descending=True).over("rid1")
    return f.filter((pl.col("p1") >= CFG["prune_p"]) & (r <= CFG["prune_k"]))


def report(fp, p, rule, sub, ngt_arr, s1s, tag):
    """Full validation report for one scorer: macro-F0.5, segments, precision/recall, folds, countries."""
    s1_idx = dense(fp["rid1"].to_numpy(), sub)
    s1max = np.zeros(len(sub)); np.maximum.at(s1max, s1_idx, p); s1max = s1max[s1_idx]
    cm = fp.select(pl.col("rid2")).with_columns(p=pl.Series(p)).select(pl.col("p").max().over("rid2"))["p"].to_numpy()
    keep = decision_mask(p, s1max, cm, rule["t"], rule["r"], rule["exclusive"])
    y = fp["y"].to_numpy().astype(bool)
    tp = np.bincount(s1_idx, weights=(keep & y), minlength=len(sub))
    npred = np.bincount(s1_idx, weights=keep, minlength=len(sub))
    f = f05_entity(tp, npred, ngt_arr)
    ctry = s1s.select("rid", "country_key").sort("rid")["country_key"].to_numpy()
    fold = sub % CFG["n_folds"]
    seg = np.where(ngt_arr == 0, "singleton", np.where(ngt_arr == 1, "one-match", "multi-match"))
    out = {"macro_f05": float(f.mean()),
           "precision_micro": float(tp.sum() / max(npred.sum(), 1)), "recall_micro": float(tp.sum() / ngt_arr.sum()),
           "pred_match_rate": float((npred > 0).mean()), "matches_per_s1": float(npred.mean()),
           "segments": {s: float(f[seg == s].mean()) for s in ("singleton", "one-match", "multi-match")},
           "countries": {c: float(f[ctry == c].mean()) for c in np.unique(ctry)},
           "folds": [float(f[fold == k].mean()) for k in range(CFG["n_folds"])]}
    fl = out["folds"]; out["fold_mean"], out["fold_std"], out["fold_min"], out["fold_max"] = (
        float(np.mean(fl)), float(np.std(fl)), float(np.min(fl)), float(np.max(fl)))
    c = out["countries"]
    if "india" in c and "us" in c:   # test-set country mix (US/India part only; France has no labels)
        out["test_mix_weighted_us_india"] = float((0.468 * c["india"] + 0.383 * c["us"]) / 0.851)
    log(f"[{tag}] " + json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()
                                   if k not in ("segments", "countries", "folds")}))
    log(f"[{tag}] segments={ {k: round(v, 4) for k, v in out['segments'].items()} } "
        f"countries={ {k: round(v, 4) for k, v in out['countries'].items()} } folds={[round(x, 4) for x in fl]}")
    return out


def train(a):
    os.makedirs(a.v2_dir, exist_ok=True)
    s1, pool = load(a.v1_dir, "train")
    rng = np.random.default_rng(CFG["seed"])
    sub = np.sort(rng.choice(s1.height, size=CFG["train_s1"], replace=False)).astype(np.int32)
    if a.smoke:
        sub = sub[:a.smoke]
    s1s = s1.filter(pl.col("rid").is_in(pl.Series(sub).implode()))
    tdf = token_df(pool, a, "train")
    pairs = candidates_v2("train", s1s, pool, a, tdf, f"{a.v1_dir}/train_cache_{CFG['train_s1']}/block")
    pairs, ngt = label(pairs, s1s, pool, os.path.join(a.data_dir, "train", "train_ground_truth.tsv"))
    ngt_arr = np.zeros(len(sub)); ngt_arr[dense(ngt["rid1"].to_numpy(), sub)] = ngt["len"].to_numpy()
    tot = ngt_arr.sum()
    log(f"V2 candidates={pairs.height:,} ({pairs.height / len(sub):.1f}/S1) recall={pairs['y'].sum() / tot:.4f}")
    ylab = pairs.select("rid1", "rid2", "y")
    files, ctx = features_v2(pairs.drop("y"), s1s, pool, f"{a.v2_dir}/train_cache")
    del pairs
    f = pl.concat([pl.read_parquet(p).join(ctx, on=["rid1", "rid2"], how="left") for p in files]).join(ylab, on=["rid1", "rid2"])
    del ctx
    cols1 = feature_columns(f)
    X = f.select(cols1).to_numpy().astype(np.float32); y = f["y"].to_numpy()
    log(f"stage1: {X.shape}")
    p1, it1 = fit_oof(X, y, f["rid1"].to_numpy(), CFG["n_folds"])
    m1 = lgb.train(LGB, lgb.Dataset(X, y), it1); m1.save_model(f"{a.v2_dir}/stage1.txt")
    del X
    f = f.with_columns(p1=pl.Series(p1))
    fp = prune(f); del f
    log(f"pruned={fp.height:,} ({fp.height / len(sub):.2f}/S1) recall={fp['y'].sum() / tot:.4f}")
    fp = add_stage2_v2(add_stage2(fp, "p1"), pool, "p1")
    cols2 = feature_columns(fp, stage2=True) + ["p1"]
    X2 = fp.select(cols2).to_numpy().astype(np.float32); y2 = fp["y"].to_numpy()
    p2, it2 = fit_oof(X2, y2, fp["rid1"].to_numpy(), CFG["n_folds"])
    m2 = lgb.train(LGB, lgb.Dataset(X2, y2), it2); m2.save_model(f"{a.v2_dir}/stage2.txt")
    s1_idx = dense(fp["rid1"].to_numpy(), sub); c_idx = fp["rid2"].to_numpy()
    best1 = tune(fp["p1"].to_numpy(), y2.astype(bool), s1_idx, c_idx, ngt_arr, log)
    best2 = tune(p2, y2.astype(bool), s1_idx, c_idx, ngt_arr, log)
    ceiling = macro_from_mask(y2.astype(bool), y2.astype(bool), s1_idx, ngt_arr)
    use = "p2" if best2[0] >= best1[0] else "p1"
    rep1 = report(fp, fp["p1"].to_numpy(), best1[1], sub, ngt_arr, s1s, "stage1")
    rep2 = report(fp, p2, best2[1], sub, ngt_arr, s1s, "stage2")
    imp = sorted(zip(cols2, m2.feature_importance("gain")), key=lambda t: -t[1])[:30]
    rep = {"cfg": CFG, "stage1_rule": best1, "stage2_rule": best2, "use": use, "cols1": cols1, "cols2": cols2,
           "oracle_ceiling_pruned": ceiling, "pruned_recall": float(fp["y"].sum() / tot),
           "pruned_per_s1": fp.height / len(sub), "report_stage1": rep1, "report_stage2": rep2,
           "top_features_stage2": [(c, float(g)) for c, g in imp]}
    json.dump(rep, open(f"{a.v2_dir}/train_report.json", "w"), indent=1)
    fp.select("rid1", "rid2", "y", "p1", pl.Series("p2", p2)).write_parquet(f"{a.v2_dir}/train_oof.parquet")
    log(f"V2 train done: use={use} val={max(best1[0], best2[0]):.5f} ceiling={ceiling:.5f}")


def predict(a):
    rep = json.load(open(f"{a.v2_dir}/train_report.json"))
    s1, pool = load(a.v1_dir, "test")
    tdf = token_df(pool, a, "test")
    pairs = candidates_v2("test", s1, pool, a, tdf, f"{a.v1_dir}/test_cache/block")
    log(f"test candidates={pairs.height:,} ({pairs.height / s1.height:.1f}/S1)")
    cache = f"{a.v2_dir}/test_cache"
    files, ctx = features_v2(pairs, s1, pool, cache)
    del pairs
    if a.prep_only:
        log("prep-only: test candidates + features ready; no predictions written")
        return
    m1 = lgb.Booster(model_file=f"{a.v2_dir}/stage1.txt")
    pdir = os.path.join(cache, "pruned"); os.makedirs(pdir, exist_ok=True)
    for i, fpth in enumerate(files):
        out = os.path.join(pdir, f"pruned_{i:04d}.parquet")
        if os.path.exists(out):
            continue
        f = pl.read_parquet(fpth).join(ctx, on=["rid1", "rid2"], how="left")
        f = f.with_columns(p1=pl.Series(m1.predict(f.select(rep["cols1"]).to_numpy().astype(np.float32))))
        f.filter(pl.col("p1") >= CFG["prune_p"]).write_parquet(out)
        log(f"  stage1 chunk {i + 1}/{len(files)}")
    del ctx
    f = pl.read_parquet(os.path.join(pdir, "*.parquet"))
    f = f.filter(pl.col("p1").rank("ordinal", descending=True).over("rid1") <= CFG["prune_k"])
    fp = add_stage2_v2(add_stage2(f, "p1"), pool, "p1"); del f
    m2 = lgb.Booster(model_file=f"{a.v2_dir}/stage2.txt")
    p2 = np.concatenate([m2.predict(fp.slice(st, 2_000_000).select(rep["cols2"]).to_numpy().astype(np.float32))
                         for st in range(0, fp.height, 2_000_000)])
    fp = fp.select("rid1", "rid2", "p1").with_columns(p2=pl.Series(p2))
    use = rep["use"]; rule = rep["stage2_rule" if use == "p2" else "stage1_rule"][1]
    p = fp[use].to_numpy()
    s1max = fp.select(pl.col(use).max().over("rid1"))[use].to_numpy()
    cmax = fp.select(pl.col(use).max().over("rid2"))[use].to_numpy()
    fp = fp.with_columns(keep=pl.Series(decision_mask(p, s1max, cmax, rule["t"], rule["r"], rule["exclusive"])))
    fp.write_parquet(os.path.join(cache, "final_scores.parquet"))
    write_outputs(fp, s1, pool, a.out_dir)
    per_c = (fp.filter("keep").join(s1.select(pl.col("rid").alias("rid1"), "country_key"), on="rid1")
             .group_by("country_key").agg(pl.len().alias("matches"), pl.col("rid1").n_unique().alias("s1_with_match")))
    log("pred by country", per_c.to_dicts())
    log(f"candidates/S1={fp.height / s1.height:.2f} matches/S1={fp['keep'].sum() / s1.height:.2f} "
        f"match_rate={fp.filter('keep')['rid1'].n_unique() / s1.height:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "predict"])
    ap.add_argument("--v1-dir", required=True); ap.add_argument("--v2-dir", required=True)
    ap.add_argument("--idx-dir", required=True, help="shared V2 index / token-df cache (pool level)")
    ap.add_argument("--data-dir", default="dataset"); ap.add_argument("--out-dir", default="output_v2")
    ap.add_argument("--prep-only", action="store_true", help="predict: stop after test candidates + features")
    ap.add_argument("--smoke", type=int, default=0, help="use only the first N of the 500k validation S1")
    a = ap.parse_args()
    train(a) if a.mode == "train" else predict(a)
