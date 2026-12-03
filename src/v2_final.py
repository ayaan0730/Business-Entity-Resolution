"""
v2_final.py - the V2 submission pipeline (train + validate + test), fast configuration.

Changes vs V1 (each measured during the V2 investigation):
  1. FULL-COMPETITION training: candidates, context and stage-2 features exist for ALL 2.2M train
     S1, exactly as at test time (fixes V1's 3.1 vs 8.9 competing-S1 mismatch).
  2. V2 retrieval: V1 index top-30 + rare-token keys top-20 + empty-address keys top-5
     (candidate recall 0.943 -> 0.967).
  3. V2 features (near-number, name shape, generator scores, combined context, sibling support,
     within-source rank).
  4. Decision layer chosen on validation among: global threshold, per-source thresholds,
     expected-F0.5 subset selection (all with / without the one-owner rule).

Training: stage-1 / stage-2 LightGBM fitted OUT-OF-FOLD on --val-n S1 drawn from V1's 500k
validation S1 (GroupKFold by S1). All other train S1 are scored by the final models only so that
competition features and one-owner decisions see a test-like density.

    python v2_final.py train   --v1-dir A --v2-dir B --idx-dir C --data-dir dataset
    python v2_final.py predict --v1-dir A --v2-dir B --idx-dir C --data-dir dataset --out-dir OUT
"""
import argparse
import glob
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(__file__))
import run_v2 as R  # noqa: E402
from features import add_stage2, feature_columns  # noqa: E402
from features_v2 import add_stage2_v2  # noqa: E402
from metrics import f05_entity  # noqa: E402
from run_pipeline import dense, label, load, write_outputs  # noqa: E402

CFG = dict(R.CFG, n_folds=3, val_n=200_000)
LGB = dict(R.LGB, learning_rate=0.2)
log = R.log


# ------------------------------------------------------------------ decision layer
def _masks_basic(df, p, t, t3, exclusive):
    thr = np.where(df["is_s3"].to_numpy() == 1, t3, t)
    keep = p >= thr
    if exclusive:
        keep &= p >= df["cmax"].to_numpy() - 1e-9
    return keep


def expected_f05_keep(df, p, floor, exclusive):
    """Per S1: pick the prefix (by p, descending) that maximises expected F0.5; empty if the
    probability that the S1 has no match beats every prefix."""
    x = df.select("rid1", "cmax").with_columns(p=pl.Series(p), i=pl.int_range(pl.len()))
    ok = (pl.col("p") >= floor)
    if exclusive:
        ok = ok & (pl.col("p") >= pl.col("cmax") - 1e-9)
    x = x.with_columns(q=pl.when(ok).then(pl.col("p")).otherwise(0.0))
    x = x.sort(["rid1", "q"], descending=[False, True])
    x = x.with_columns(k=pl.int_range(1, pl.len() + 1).over("rid1"), tp=pl.col("q").cum_sum().over("rid1"),
                       nexp=pl.col("p").sum().over("rid1"),
                       pempty=(1 - pl.col("p").clip(0, 0.999999)).log().sum().over("rid1").exp())
    x = x.with_columns(ef=pl.when(pl.col("q") > 0).then(1.25 * pl.col("tp") / (pl.col("k") + 0.25 * pl.col("nexp")))
                       .otherwise(-1.0))
    x = x.with_columns(best=pl.col("ef").max().over("rid1"))
    x = x.with_columns(bestk=pl.when(pl.col("ef") == pl.col("best")).then(pl.col("k")).otherwise(None).min().over("rid1"))
    x = x.with_columns(keep=(pl.col("best") > pl.col("pempty")) & (pl.col("k") <= pl.col("bestk")) & (pl.col("q") > 0))
    return x.sort("i")["keep"].to_numpy()


def apply_rule(df, p, rule):
    if rule["kind"] == "expf":
        return expected_f05_keep(df, p, rule["floor"], rule["exclusive"])
    return _masks_basic(df, p, rule["t"], rule.get("t3", rule["t"]), rule["exclusive"])


def macro(df, keep, sub, ngt_arr):
    s1_idx = dense(df["rid1"].to_numpy(), sub); y = df["y"].to_numpy().astype(bool)
    tp = np.bincount(s1_idx, weights=(keep & y), minlength=len(sub))
    npred = np.bincount(s1_idx, weights=keep, minlength=len(sub))
    return f05_entity(tp, npred, ngt_arr), tp, npred


def tune_all(df, p, sub, ngt_arr):
    """df: validation rows with y, rid1, is_s3, cmax (max p over ALL S1 incl. competition)."""
    res = []
    for ex in (True, False):
        for t in np.round(np.arange(0.40, 0.92, 0.02), 3):
            r = {"kind": "global", "t": float(t), "exclusive": ex}
            res.append((macro(df, apply_rule(df, p, r), sub, ngt_arr)[0].mean(), r))
    best_g = max(res, key=lambda z: z[0])
    ex = best_g[1]["exclusive"]
    src = []
    for t in np.round(np.arange(0.40, 0.92, 0.03), 3):
        for t3 in np.round(np.arange(0.40, 0.92, 0.03), 3):
            r = {"kind": "source", "t": float(t), "t3": float(t3), "exclusive": ex}
            src.append((macro(df, apply_rule(df, p, r), sub, ngt_arr)[0].mean(), r))
    best_s = max(src, key=lambda z: z[0])
    ef = []
    for ex2 in (True, False):
        for fl in (0.05, 0.1, 0.2, 0.3, 0.4):
            r = {"kind": "expf", "floor": fl, "exclusive": ex2}
            ef.append((macro(df, apply_rule(df, p, r), sub, ngt_arr)[0].mean(), r))
    best_e = max(ef, key=lambda z: z[0])
    table = {"global": best_g, "source_specific": best_s, "expected_f05": best_e}
    for k, (sc, r) in table.items():
        log(f"  [decision] {k:16s} macro-F0.5={sc:.5f} rule={r}")
    return max(table.values(), key=lambda z: z[0]), table


def full_report(df, p, rule, sub, ngt_arr, ctry, tag):
    keep = apply_rule(df, p, rule)
    f, tp, npred = macro(df, keep, sub, ngt_arr)
    fold = sub % CFG["n_folds"]
    seg = np.where(ngt_arr == 0, "singleton", np.where(ngt_arr == 1, "one-match", "multi-match"))
    fl = [float(f[fold == k].mean()) for k in range(CFG["n_folds"])]
    c = {cc: float(f[ctry == cc].mean()) for cc in np.unique(ctry)}
    out = {"macro_f05": float(f.mean()), "precision_micro": float(tp.sum() / max(npred.sum(), 1)),
           "recall_micro": float(tp.sum() / ngt_arr.sum()), "pred_match_rate": float((npred > 0).mean()),
           "matches_per_s1": float(npred.mean()),
           "singleton_f05": float(f[seg == "singleton"].mean()), "one_match_f05": float(f[seg == "one-match"].mean()),
           "multi_match_f05": float(f[seg == "multi-match"].mean()), "countries": c, "folds": fl,
           "fold_std": float(np.std(fl)), "fold_min": float(min(fl)), "fold_max": float(max(fl)),
           "test_mix_weighted_us_india": float((0.468 * c.get("india", 0) + 0.383 * c.get("us", 0)) / 0.851)}
    log(f"[{tag}] " + json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}))
    return out


# ------------------------------------------------------------------ train
def train(a):
    os.makedirs(a.v2_dir, exist_ok=True)
    s1, pool = load(a.v1_dir, "train")
    rng = np.random.default_rng(CFG["seed"])
    sub500 = np.sort(rng.choice(s1.height, size=CFG["train_s1"], replace=False)).astype(np.int32)
    sub = np.sort(np.random.default_rng(7).choice(sub500, size=min(a.val_n, len(sub500)), replace=False)).astype(np.int32)
    in_val = pl.col("rid1").is_in(pl.Series(sub).implode())
    fc = a.fc_dir                                       # full-competition candidates + features (already built)
    files = sorted(glob.glob(f"{fc}/train_cache/feat/*.parquet"))
    if a.max_chunks:
        files = files[:a.max_chunks]
    pairs_y = pl.read_parquet(f"{fc}/train_cands.parquet").select("rid1", "rid2")
    pairs_y, ngt_all = label(pairs_y, s1, pool, os.path.join(a.data_dir, "train", "train_ground_truth.tsv"))
    ylab = pairs_y.select("rid1", "rid2", "y"); del pairs_y
    ngt = ngt_all.filter(in_val)
    ngt_arr = np.zeros(len(sub)); ngt_arr[dense(ngt["rid1"].to_numpy(), sub)] = ngt["len"].to_numpy()
    tot = ngt_arr.sum()

    # ---- stage 1 (no context table in RAM while training -> no paging)
    f = pl.read_parquet(f"{fc}/train_rows.parquet").filter(in_val)
    log(f"validation S1={len(sub):,}  rows={f.height:,}  cand recall={f['y'].sum() / tot:.4f}")
    cols1 = feature_columns(f)
    m1p, oofp = f"{a.v2_dir}/stage1.txt", f"{a.v2_dir}/stage1_oof.parquet"
    if not os.path.exists(oofp):
        X = f.select(cols1).to_numpy().astype(np.float32); y = f["y"].to_numpy()
        R.LGB.update(LGB); R.CFG["n_folds"] = CFG["n_folds"]
        p1, it1 = R.fit_oof(X, y, f["rid1"].to_numpy(), CFG["n_folds"], rounds=2000)
        lgb.train(LGB, lgb.Dataset(X, y), it1).save_model(m1p)
        f.select("rid1", "rid2").with_columns(p1=pl.Series(p1)).write_parquet(oofp)
        del X
    f = f.join(pl.read_parquet(oofp), on=["rid1", "rid2"])
    fp_val = R.prune(f); del f
    m1 = lgb.Booster(model_file=m1p)

    # ---- other train S1: final stage-1 model (competition only), per-chunk checkpoints
    ctx = pl.read_parquet(f"{fc}/train_cache/context.parquet")
    pdir = f"{a.v2_dir}/pruned_rest"; os.makedirs(pdir, exist_ok=True)
    for i, pth in enumerate(files):
        out = os.path.join(pdir, f"p_{i:04d}.parquet")
        if os.path.exists(out):
            continue
        g = pl.read_parquet(pth).filter(~in_val).join(ctx, on=["rid1", "rid2"], how="left")
        pr = m1.predict(g.select(cols1).to_numpy().astype(np.float32)) if g.height else np.zeros(0)
        g.with_columns(p1=pl.Series(pr).cast(pl.Float32)).filter(pl.col("p1") >= CFG["prune_p"]).join(
            ylab, on=["rid1", "rid2"]).write_parquet(out)
        log(f"  competition scoring chunk {i + 1}/{len(files)}")
    del ctx, ylab
    rest = pl.read_parquet(os.path.join(pdir, "*.parquet"))
    rest = rest.filter(pl.col("p1").rank("ordinal", descending=True).over("rid1") <= CFG["prune_k"])
    fp_val = fp_val.with_columns(pl.col("p1").cast(pl.Float32))
    fp = pl.concat([fp_val.with_columns(is_val=pl.lit(True)), rest.select(fp_val.columns).with_columns(is_val=pl.lit(False))])
    del rest, fp_val
    log(f"pruned: validation {fp['is_val'].sum() / len(sub):.2f}/S1 recall={fp.filter('is_val')['y'].sum() / tot:.4f}; total rows {fp.height:,}")

    # ---- stage 2 (competition over all S1)
    fp = add_stage2_v2(add_stage2(fp, "p1"), pool, "p1")
    cols2 = [c for c in feature_columns(fp, stage2=True) if c != "is_val"] + ["p1"]
    fv = fp.filter("is_val"); fr = fp.filter(~pl.col("is_val")); del fp
    X2 = fv.select(cols2).to_numpy().astype(np.float32); y2 = fv["y"].to_numpy()
    p2, it2 = R.fit_oof(X2, y2, fv["rid1"].to_numpy(), CFG["n_folds"], rounds=2000)
    m2 = lgb.train(LGB, lgb.Dataset(X2, y2), it2); m2.save_model(f"{a.v2_dir}/stage2.txt")
    p2r = m2.predict(fr.select(cols2).to_numpy().astype(np.float32)) if fr.height else np.zeros(0)

    # ---- decision layer (validation S1; competition from all S1)
    allp = pl.concat([fv.select("rid1", "rid2", "p1", pl.Series("p2", p2, dtype=pl.Float64)),
                      fr.select("rid1", "rid2", "p1", pl.Series("p2", p2r, dtype=pl.Float64))])
    cm = allp.group_by("rid2").agg(cmax_p1=pl.col("p1").max(), cmax_p2=pl.col("p2").max())
    val = fv.select("rid1", "rid2", "y", "p1", "is_s3").with_columns(p2=pl.Series(p2)).join(cm, on="rid2", how="left")
    ctry = s1.filter(pl.col("rid").is_in(pl.Series(sub).implode())).sort("rid")["country_key"].to_numpy()
    results = {}
    for col in ("p1", "p2"):
        d = val.with_columns(cmax=pl.col(f"cmax_{col}"))
        best, table = tune_all(d, d[col].to_numpy(), sub, ngt_arr)
        rep = full_report(d, d[col].to_numpy(), best[1], sub, ngt_arr, ctry, f"{col} best")
        results[col] = {"best_rule": best[1], "best_f05": best[0], "table": {k: [v[0], v[1]] for k, v in table.items()}, "report": rep}
    use = "p2" if results["p2"]["best_f05"] >= results["p1"]["best_f05"] else "p1"
    yv = fv["y"].to_numpy().astype(bool)
    ceiling = macro(val, yv, sub, ngt_arr)[0].mean()

    # V1 reference on the SAME validation S1 (V1 OOF, V1 rule, V1's own - optimistic - competition)
    v1 = pl.read_parquet(f"{a.v1_dir}/train_oof.parquet").filter(in_val)
    v1 = v1.with_columns(cmax=pl.col("p2").max().over("rid2"), is_s3=pl.lit(0))
    v1_score = macro(v1, apply_rule(v1, v1["p2"].to_numpy(), {"kind": "global", "t": 0.68, "exclusive": True}),
                     sub, ngt_arr)[0].mean()
    rep = {"cfg": CFG, "lgb": LGB, "use": use, "rule": results[use]["best_rule"], "val_f05": results[use]["best_f05"],
           "v1_same_s1": float(v1_score), "oracle_ceiling_pruned": float(ceiling),
           "pruned_recall": float(fv["y"].sum() / tot), "pruned_per_s1": fv.height / len(sub),
           "candidate_recall": None, "results": results, "cols1": cols1, "cols2": cols2,
           "top_features_stage2": sorted(zip(cols2, map(float, m2.feature_importance("gain"))), key=lambda t: -t[1])[:25]}
    json.dump(rep, open(f"{a.v2_dir}/train_report.json", "w"), indent=1, default=str)
    log(f"V2 FINAL VALIDATION: use={use} F0.5={rep['val_f05']:.5f} | V1 on same S1 (V1 setup)={v1_score:.5f} | "
        f"ceiling={ceiling:.5f} | rule={rep['rule']}")


# ------------------------------------------------------------------ predict
def predict(a):
    rep = json.load(open(f"{a.v2_dir}/train_report.json"))
    s1, pool = load(a.v1_dir, "test")
    tdf = R.token_df(pool, a, "test")
    pairs = R.candidates_v2("test", s1, pool, a, tdf, f"{a.v1_dir}/test_cache/block")
    log(f"test candidates={pairs.height:,} ({pairs.height / s1.height:.1f}/S1)")
    cache = f"{a.v2_dir}/test_cache"
    files, ctx = R.features_v2(pairs, s1, pool, cache)
    del pairs
    m1 = lgb.Booster(model_file=f"{a.v2_dir}/stage1.txt")
    pdir = os.path.join(cache, "pruned"); os.makedirs(pdir, exist_ok=True)
    for i, pth in enumerate(files):
        out = os.path.join(pdir, f"pruned_{i:04d}.parquet")
        if os.path.exists(out):
            continue
        g = pl.read_parquet(pth).join(ctx, on=["rid1", "rid2"], how="left")
        g = g.with_columns(p1=pl.Series(m1.predict(g.select(rep["cols1"]).to_numpy().astype(np.float32))).cast(pl.Float32))
        g.filter(pl.col("p1") >= CFG["prune_p"]).write_parquet(out)
        log(f"  stage1 chunk {i + 1}/{len(files)}")
    del ctx
    f = pl.read_parquet(os.path.join(pdir, "*.parquet"))
    f = f.filter(pl.col("p1").rank("ordinal", descending=True).over("rid1") <= CFG["prune_k"])
    fp = add_stage2_v2(add_stage2(f, "p1"), pool, "p1"); del f
    m2 = lgb.Booster(model_file=f"{a.v2_dir}/stage2.txt")
    p2 = np.concatenate([m2.predict(fp.slice(st, 2_000_000).select(rep["cols2"]).to_numpy().astype(np.float32))
                         for st in range(0, fp.height, 2_000_000)])
    fp = fp.select("rid1", "rid2", "p1", "is_s3").with_columns(p2=pl.Series(p2))
    use = rep["use"]
    fp = fp.with_columns(cmax=pl.col(use).max().over("rid2"))
    keep = apply_rule(fp, fp[use].to_numpy(), rep["rule"])
    fp = fp.with_columns(keep=pl.Series(keep))
    fp.write_parquet(os.path.join(cache, "final_scores.parquet"))
    write_outputs(fp, s1, pool, a.out_dir)
    per_c = (fp.filter("keep").join(s1.select(pl.col("rid").alias("rid1"), "country_key"), on="rid1")
             .group_by("country_key").agg(pl.len().alias("matches"), pl.col("rid1").n_unique().alias("s1_with_match")))
    log("pred by country", per_c.to_dicts())
    log(f"candidates/S1={fp.height / s1.height:.2f} matches/S1={int(keep.sum()) / s1.height:.2f} "
        f"match_rate={fp.filter('keep')['rid1'].n_unique() / s1.height:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "predict"])
    ap.add_argument("--v1-dir", required=True); ap.add_argument("--v2-dir", required=True)
    ap.add_argument("--idx-dir", required=True); ap.add_argument("--fc-dir", default="")
    ap.add_argument("--data-dir", default="dataset"); ap.add_argument("--out-dir", default="output_v2")
    ap.add_argument("--val-n", type=int, default=CFG["val_n"]); ap.add_argument("--max-chunks", type=int, default=0)
    a = ap.parse_args()
    train(a) if a.mode == "train" else predict(a)
