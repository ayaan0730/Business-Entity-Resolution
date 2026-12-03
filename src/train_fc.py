"""
train_fc.py - V2 training with FULL COMPETITION (fixes V1's train/test mismatch).

V1 generated candidates only for the 500k training S1, so each candidate record was contested by
~3.1 S1 on average, but at test time (all 1.73M S1 present) by ~8.9. Competition features
(records' rank among competing S1, margins, one-owner rule) were therefore learned in a much
less crowded setting than the test set -> over-confident validation (0.9514) vs leaderboard 0.941.

Here candidates / context / stage-2 features are computed for ALL 2.2M train S1, exactly as at
test time. The model is fitted and validated out-of-fold on the SAME 500k S1 as V1; the remaining
S1 are scored by the final models only so that they provide realistic competition.

    python train_fc.py --v1-dir <V1 art> --v2-dir <out> --idx-dir <shared V2 idx> --data-dir dataset
"""
import argparse
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(__file__))
import run_v2 as R  # noqa: E402
from features import add_stage2, feature_columns  # noqa: E402
from features_v2 import add_stage2_v2  # noqa: E402
from metrics import decision_mask, f05_entity, macro_from_mask  # noqa: E402
from run_pipeline import dense, label, load  # noqa: E402

CFG, log = R.CFG, R.log


def v1_blocks_all(s1_all, a):
    """V1 top-30 blocking for ALL train S1: reuse V1's 500k cache, generate the rest with the V1 index."""
    from blocking import generate
    out = f"{a.v2_dir}/v1_block_all"
    if os.path.exists(os.path.join(out, "all.parquet")):
        return out
    have = pl.read_parquet(f"{a.v1_dir}/train_cache_{CFG['train_s1']}/block/*.parquet")
    rest = s1_all.filter(~pl.col("rid").is_in(have["rid1"].unique().implode()))
    d = f"{a.v2_dir}/v1_block_rest"
    post = pl.read_parquet(f"{a.v1_dir}/train_index/postings.parquet")
    generate(rest, post, CFG["k_v1"], d, chunk=50_000, log=log)
    del post
    os.makedirs(out, exist_ok=True)
    pl.concat([have, pl.read_parquet(os.path.join(d, "*.parquet"))]).write_parquet(os.path.join(out, "all.parquet"))
    return out


def tune_fc(x, col, sub, ngt_arr):
    p = x[col].to_numpy(); y = x["y"].to_numpy().astype(bool)
    s1_idx = dense(x["rid1"].to_numpy(), sub)
    s1max = np.zeros(len(sub)); np.maximum.at(s1max, s1_idx, p); s1max = s1max[s1_idx]
    cmax = x["cmax"].to_numpy()
    best = (-1.0, None)
    for exclusive in (True, False):
        for r in (0.0, 0.2, 0.4, 0.6):
            for t in np.round(np.arange(0.30, 0.95, 0.01), 3):
                sc = macro_from_mask(decision_mask(p, s1max, cmax, t, r, exclusive), y, s1_idx, ngt_arr)
                if sc > best[0]:
                    best = (float(sc), {"t": float(t), "r": float(r), "exclusive": bool(exclusive)})
    log(f"  [decide {col}] best macro-F0.5={best[0]:.5f} rule={best[1]}")
    return best


def report_fc(val, col, cmcol, rule, sub, ngt_arr, s1s, tag):
    p = val[col].to_numpy(); s1_idx = dense(val["rid1"].to_numpy(), sub)
    s1max = np.zeros(len(sub)); np.maximum.at(s1max, s1_idx, p); s1max = s1max[s1_idx]
    keep = decision_mask(p, s1max, val[cmcol].to_numpy(), rule["t"], rule["r"], rule["exclusive"])
    y = val["y"].to_numpy().astype(bool)
    tp = np.bincount(s1_idx, weights=(keep & y), minlength=len(sub))
    npred = np.bincount(s1_idx, weights=keep, minlength=len(sub))
    f = f05_entity(tp, npred, ngt_arr)
    ctry = s1s.sort("rid")["country_key"].to_numpy()
    fold = sub % CFG["n_folds"]
    seg = np.where(ngt_arr == 0, "singleton", np.where(ngt_arr == 1, "one-match", "multi-match"))
    out = {"macro_f05": float(f.mean()), "precision_micro": float(tp.sum() / max(npred.sum(), 1)),
           "recall_micro": float(tp.sum() / ngt_arr.sum()), "pred_match_rate": float((npred > 0).mean()),
           "matches_per_s1": float(npred.mean()),
           "segments": {s: float(f[seg == s].mean()) for s in ("singleton", "one-match", "multi-match")},
           "countries": {c: float(f[ctry == c].mean()) for c in np.unique(ctry)},
           "folds": [float(f[fold == k].mean()) for k in range(CFG["n_folds"])]}
    fl = out["folds"]
    out.update(fold_mean=float(np.mean(fl)), fold_std=float(np.std(fl)), fold_min=float(np.min(fl)),
               fold_max=float(np.max(fl)))
    c = out["countries"]
    out["test_mix_weighted_us_india"] = float((0.468 * c.get("india", 0) + 0.383 * c.get("us", 0)) / 0.851)
    log(f"[{tag}] " + json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()
                                   if k not in ("segments", "countries", "folds")}))
    log(f"[{tag}] segments={ {k: round(v, 4) for k, v in out['segments'].items()} } "
        f"countries={ {k: round(v, 4) for k, v in out['countries'].items()} } folds={[round(x, 4) for x in fl]}")
    return out


def main(a):
    os.makedirs(a.v2_dir, exist_ok=True)
    s1, pool = load(a.v1_dir, "train")
    rng = np.random.default_rng(CFG["seed"])
    sub = np.sort(rng.choice(s1.height, size=CFG["train_s1"], replace=False)).astype(np.int32)
    subs = pl.Series("rid1", sub)
    in_sub = pl.col("rid1").is_in(subs.implode())
    tdf = R.token_df(pool, a, "train")
    pairs = R.candidates_v2("train", s1, pool, a, tdf, v1_blocks_all(s1, a))
    pairs, ngt_all = label(pairs, s1, pool, os.path.join(a.data_dir, "train", "train_ground_truth.tsv"))
    ngt = ngt_all.filter(in_sub)
    ngt_arr = np.zeros(len(sub)); ngt_arr[dense(ngt["rid1"].to_numpy(), sub)] = ngt["len"].to_numpy()
    tot = ngt_arr.sum()
    log(f"FC candidates all={pairs.height:,} ({pairs.height / s1.height:.1f}/S1); "
        f"validation-S1 recall={pairs.filter(in_sub)['y'].sum() / tot:.4f}")
    ylab = pairs.select("rid1", "rid2", "y")
    files, ctx = R.features_v2(pairs.drop("y"), s1, pool, f"{a.v2_dir}/train_cache")
    del pairs

    # ---- stage 1 on validation-S1 rows (same 500k / folds as V1)
    tr_path = f"{a.v2_dir}/train_rows.parquet"
    if not os.path.exists(tr_path):
        pl.concat([pl.read_parquet(p).filter(in_sub).join(ctx, on=["rid1", "rid2"], how="left") for p in files]
                  ).join(ylab, on=["rid1", "rid2"]).write_parquet(tr_path)
    if a.features_only:
        log("features-only: full-competition candidates, features, context and train_rows written")
        return
    f = pl.read_parquet(tr_path)
    cols1 = feature_columns(f)
    m1p, oofp = f"{a.v2_dir}/stage1.txt", f"{a.v2_dir}/stage1_oof.npy"
    if not os.path.exists(oofp):
        X = f.select(cols1).to_numpy().astype(np.float32); y = f["y"].to_numpy()
        log(f"stage1: {X.shape}")
        p1, it1 = R.fit_oof(X, y, f["rid1"].to_numpy(), CFG["n_folds"])
        lgb.train(R.LGB, lgb.Dataset(X, y), it1).save_model(m1p); np.save(oofp, p1)
        del X
    p1 = np.load(oofp); m1 = lgb.Booster(model_file=m1p)
    fp_sub = R.prune(f.with_columns(p1=pl.Series(p1))); del f

    # ---- other S1: final stage-1 model -> prune (competition only), checkpointed per chunk
    pdir = f"{a.v2_dir}/pruned_rest"; os.makedirs(pdir, exist_ok=True)
    for i, pth in enumerate(files):
        out = os.path.join(pdir, f"p_{i:04d}.parquet")
        if os.path.exists(out):
            continue
        g = pl.read_parquet(pth).filter(~in_sub).join(ctx, on=["rid1", "rid2"], how="left")
        pr = m1.predict(g.select(cols1).to_numpy().astype(np.float32)) if g.height else np.zeros(0)
        g.with_columns(p1=pl.Series(pr, dtype=pl.Float64)).filter(pl.col("p1") >= CFG["prune_p"]).join(
            ylab, on=["rid1", "rid2"]).write_parquet(out)
        log(f"  stage1 competition chunk {i + 1}/{len(files)}")
    del ctx, ylab
    rest = pl.read_parquet(os.path.join(pdir, "*.parquet"))
    rest = rest.filter(pl.col("p1").rank("ordinal", descending=True).over("rid1") <= CFG["prune_k"])
    fp = pl.concat([fp_sub.with_columns(is_val=pl.lit(True)),
                    rest.select(fp_sub.columns).with_columns(pl.col("p1").cast(fp_sub.schema["p1"]), is_val=pl.lit(False))])
    del rest, fp_sub
    log(f"pruned all={fp.height:,}; validation {fp['is_val'].sum() / len(sub):.2f}/S1 "
        f"recall={fp.filter('is_val')['y'].sum() / tot:.4f}")

    # ---- stage 2 with competition over ALL S1
    fp = add_stage2_v2(add_stage2(fp, "p1"), pool, "p1")
    cols2 = [c for c in feature_columns(fp, stage2=True) if c != "is_val"] + ["p1"]
    fv = fp.filter("is_val"); fr = fp.filter(~pl.col("is_val")); del fp
    X2 = fv.select(cols2).to_numpy().astype(np.float32); y2 = fv["y"].to_numpy()
    log(f"stage2: {X2.shape}")
    p2, it2 = R.fit_oof(X2, y2, fv["rid1"].to_numpy(), CFG["n_folds"])
    m2 = lgb.train(R.LGB, lgb.Dataset(X2, y2), it2); m2.save_model(f"{a.v2_dir}/stage2.txt")
    p2r = m2.predict(fr.select(cols2).to_numpy().astype(np.float32)) if fr.height else np.zeros(0)
    del X2

    # ---- decision tuning on validation S1; one-owner competition includes the other S1
    allp = pl.concat([fv.select("rid1", "rid2", "y", "p1", pl.Series("p2", p2)),
                      fr.select("rid1", "rid2", "y", "p1", pl.Series("p2", p2r))])
    res = {}
    for col in ("p1", "p2"):
        x = allp.with_columns(cmax=pl.col(col).max().over("rid2")).filter(in_sub)
        res[col] = tune_fc(x, col, sub, ngt_arr)
    yv = fv["y"].to_numpy().astype(bool)
    ceiling = macro_from_mask(yv, yv, dense(fv["rid1"].to_numpy(), sub), ngt_arr)
    use = "p2" if res["p2"][0] >= res["p1"][0] else "p1"
    cm = allp.group_by("rid2").agg(cmax1=pl.col("p1").max(), cmax2=pl.col("p2").max())
    val = fv.select("rid1", "rid2", "y", "p1").with_columns(p2=pl.Series(p2)).join(cm, on="rid2", how="left")
    s1s = s1.filter(pl.col("rid").is_in(subs.implode()))
    rep1 = report_fc(val, "p1", "cmax1", res["p1"][1], sub, ngt_arr, s1s, "stage1")
    rep2 = report_fc(val, "p2", "cmax2", res["p2"][1], sub, ngt_arr, s1s, "stage2")
    imp = sorted(zip(cols2, m2.feature_importance("gain")), key=lambda t: -t[1])[:30]
    rep = {"cfg": CFG, "stage1_rule": res["p1"], "stage2_rule": res["p2"], "use": use, "cols1": cols1,
           "cols2": cols2, "oracle_ceiling_pruned": ceiling, "pruned_recall": float(fv["y"].sum() / tot),
           "pruned_per_s1": fv.height / len(sub), "report_stage1": rep1, "report_stage2": rep2,
           "top_features_stage2": [(c, float(g)) for c, g in imp], "full_competition": True}
    json.dump(rep, open(f"{a.v2_dir}/train_report.json", "w"), indent=1)
    val.write_parquet(f"{a.v2_dir}/train_oof.parquet")
    log(f"V2-FC train done: use={use} val={max(res['p1'][0], res['p2'][0]):.5f} ceiling={ceiling:.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-dir", required=True); ap.add_argument("--v2-dir", required=True)
    ap.add_argument("--idx-dir", required=True); ap.add_argument("--data-dir", default="dataset")
    ap.add_argument("--features-only", action="store_true",
                    help="stop after candidates/features/train_rows (the inputs of v2_final.py train)")
    main(ap.parse_args())
