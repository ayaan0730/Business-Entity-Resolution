"""
run_pipeline.py - end-to-end entity resolution.

    prep (normalise, cached parquet)                               -> prep.py
    blocking: IDF inverted index, top-K_BLOCK per S1               -> blocking.py
    stage 1 : LightGBM on pair + context features (OOF on train)   -> features.py
    prune   : keep pairs with p1 >= PRUNE_P (top PRUNE_K per S1)   => candidate_pairs.tsv
    stage 2 : LightGBM + collective features (competition between S1s for a record)
    decide  : threshold / relative / one-owner rule tuned on OOF macro-F0.5

Usage (from student_resource/):
    python <src>/prep.py         --data-dir dataset --art-dir artifacts
    python <src>/run_pipeline.py train   --data-dir dataset --art-dir artifacts
    python <src>/run_pipeline.py predict --data-dir dataset --art-dir artifacts --out-dir output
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
from blocking import candidate_index, generate  # noqa: E402
from features import add_stage2, build, feature_columns  # noqa: E402
from metrics import decision_mask, macro_from_mask, tune  # noqa: E402

CFG = dict(k_block=30, prune_p=0.02, prune_k=12, train_s1=500_000, n_folds=4, seed=42)
LGB = dict(objective="binary", learning_rate=0.1, num_leaves=127, min_data_in_leaf=50,
           feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
           max_bin=255, verbose=-1, seed=42, num_threads=12)
T0 = time.time()


def _mem():
    """(current working set, peak working set) in GB; Windows via psapi, else ru_maxrss."""
    try:
        import ctypes
        import ctypes.wintypes as w

        class PMC(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("pf", w.DWORD), ("peak", ctypes.c_size_t), ("ws", ctypes.c_size_t)] +                        [(f"x{i}", ctypes.c_size_t) for i in range(6)]
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = w.HANDLE
        k.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(PMC), w.DWORD]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.ws / 2**30, c.peak / 2**30
    except Exception:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        return r, r


def log(*a):
    ws, peak = _mem()
    print(f"[{time.time() - T0:7.0f}s ram={ws:4.1f}G peak={peak:4.1f}G]", *a, flush=True)


def load(art, split):
    s1 = pl.read_parquet(f"{art}/{split}_s1.parquet").with_row_index("rid").with_columns(pl.col("rid").cast(pl.Int32))
    cand = (pl.concat([pl.read_parquet(f"{art}/{split}_s2.parquet"), pl.read_parquet(f"{art}/{split}_s3.parquet")])
            .with_row_index("rid").with_columns(pl.col("rid").cast(pl.Int32)))
    return s1, cand


def candidates(s1, cand, cfg, cache_dir, index_dir):
    """Checkpointed blocking: index parts under index_dir + one parquet per S1 chunk."""
    post = candidate_index(cand, index_dir, log=log)
    c = generate(s1, post, cfg["k_block"], os.path.join(cache_dir, "block"), log=log)
    del post
    return c


def features_chunked(pairs, s1, cand, cache_dir, step=3_000_000):
    """Pairwise features per 3M-pair chunk (checkpointed), then the cross-S1 context columns
    from one slim global table. Returns the list of per-chunk feature files and the context
    table; feature chunks are joined with context lazily so the full matrix never has to sit
    in memory at once."""
    from features import CONTEXT_INPUTS, add_context
    fdir = os.path.join(cache_dir, "feat"); os.makedirs(fdir, exist_ok=True)
    pairs = pairs.sort("rid1", "rid2")
    files = []
    for i, st in enumerate(range(0, pairs.height, step)):
        path = os.path.join(fdir, f"feat_{i:04d}.parquet")
        files.append(path)
        if os.path.exists(path):
            continue
        build(pairs.slice(st, step), s1, cand).write_parquet(path)
        log(f"  features {min(st + step, pairs.height):,}/{pairs.height:,}")
    cpath = os.path.join(cache_dir, "context.parquet")
    if not os.path.exists(cpath):
        slim = pl.scan_parquet(files).select(CONTEXT_INPUTS).collect()
        ctx = add_context(slim).drop(["bs", "n_tset", "a_tset"])
        ctx.write_parquet(cpath)
        del slim, ctx
        log("  context features done")
    return files, pl.read_parquet(cpath)


def load_features(files, ctx):
    return pl.concat([pl.read_parquet(fp).join(ctx, on=["rid1", "rid2"], how="left") for fp in files])


def fit_oof(X, y, groups, n_folds, rounds=2000):
    oof = np.zeros(len(y), np.float32)
    iters = []
    fold = groups % n_folds
    for k in range(n_folds):
        tr, va = fold != k, fold == k
        m = lgb.train(LGB, lgb.Dataset(X[tr], y[tr]), rounds, valid_sets=[lgb.Dataset(X[va], y[va])],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[va] = m.predict(X[va], num_iteration=m.best_iteration)
        iters.append(m.best_iteration)
        log(f"    fold {k}: iters={m.best_iteration}")
    return oof, int(np.mean(iters) * 1.1) + 1


def label(pairs, s1, cand, gt_path):
    gt = pl.read_csv(gt_path, separator="\t", infer_schema=False)
    e = (gt.with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
         .filter(pl.col("matched_entity_ids") != "")
         .join(s1.select(pl.col("rid").alias("rid1"), "entity_id"), left_on="source1_entity_id", right_on="entity_id")
         .join(cand.select(pl.col("rid").alias("rid2"), "entity_id"), left_on="matched_entity_ids", right_on="entity_id")
         .select("rid1", "rid2").with_columns(y=pl.lit(1, pl.Int8)))
    ngt = e.group_by("rid1").len()
    pairs = pairs.join(e, on=["rid1", "rid2"], how="left").with_columns(pl.col("y").fill_null(0))
    return pairs, ngt


def dense(rid1, all_rids):
    """Map rid1 values to a dense 0..n-1 index over all_rids (sorted)."""
    return np.searchsorted(all_rids, rid1)


def train(a):
    cfg = CFG
    s1, cand = load(a.art_dir, "train")
    rng = np.random.default_rng(cfg["seed"])
    sub = np.sort(rng.choice(s1.height, size=min(cfg["train_s1"], s1.height), replace=False)).astype(np.int32)
    s1s = s1.filter(pl.col("rid").is_in(pl.Series(sub).implode()))
    log(f"train S1 subset {s1s.height:,} ; pool {cand.height:,}")
    cache = f"{a.art_dir}/train_cache_{cfg['train_s1']}"
    pairs = candidates(s1s, cand, cfg, cache, f"{a.art_dir}/train_index")
    pairs, ngt = label(pairs, s1s, cand, os.path.join(a.data_dir, "train", "train_ground_truth.tsv"))
    ngt_arr = np.zeros(len(sub)); ngt_arr[dense(ngt["rid1"].to_numpy(), sub)] = ngt["len"].to_numpy()
    tot = ngt_arr.sum()
    log(f"blocking pairs={pairs.height:,} ({pairs.height / len(sub):.1f}/S1) recall={pairs['y'].sum() / tot:.4f}")

    y_by_rid = pairs.select("rid1", "rid2", "y")
    files, ctx = features_chunked(pairs.drop("y"), s1s, cand, cache)
    f = load_features(files, ctx).join(y_by_rid, on=["rid1", "rid2"], how="left")
    del ctx
    cols1 = feature_columns(f)
    X = f.select(cols1).to_numpy().astype(np.float32); y = f["y"].to_numpy()
    groups = f["rid1"].to_numpy()
    log(f"stage1: {X.shape} features")
    p1, it1 = fit_oof(X, y, groups, cfg["n_folds"])
    m1 = lgb.train(LGB, lgb.Dataset(X, y), it1)
    m1.save_model(f"{a.art_dir}/stage1.txt")
    del X
    f = f.with_columns(p1=pl.Series(p1))

    # ---- prune -> this is the candidate set the final (stage-2) model scores
    fp = prune(f, cfg)
    log(f"pruned pairs={fp.height:,} ({fp.height / len(sub):.2f}/S1) recall={fp['y'].sum() / tot:.4f}")
    fp = add_stage2(fp, "p1")
    cols2 = feature_columns(fp, stage2=True) + ["p1"]
    X2 = fp.select(cols2).to_numpy().astype(np.float32); y2 = fp["y"].to_numpy()
    p2, it2 = fit_oof(X2, y2, fp["rid1"].to_numpy(), cfg["n_folds"])
    m2 = lgb.train(LGB, lgb.Dataset(X2, y2), it2)
    m2.save_model(f"{a.art_dir}/stage2.txt")

    s1_idx = dense(fp["rid1"].to_numpy(), sub)
    c_idx = fp["rid2"].to_numpy()
    best1 = tune(p1_pruned := fp["p1"].to_numpy(), y2.astype(bool), s1_idx, c_idx, ngt_arr, log)
    best2 = tune(p2, y2.astype(bool), s1_idx, c_idx, ngt_arr, log)
    ceiling = macro_from_mask(y2.astype(bool), y2.astype(bool), s1_idx, ngt_arr)
    log(f"oracle ceiling (perfect matcher on pruned set) = {ceiling:.5f}")
    imp = sorted(zip(cols2, m2.feature_importance("gain")), key=lambda t: -t[1])[:25]
    use = "p2" if best2[0] >= best1[0] else "p1"
    log(f"final scorer = {use} (validation macro-F0.5 {max(best1[0], best2[0]):.5f})")
    report = {"cfg": cfg, "stage1_rule": best1, "stage2_rule": best2, "ceiling": ceiling, "use": use,
              "cols1": cols1, "cols2": cols2, "top_features_stage2": [(c, float(g)) for c, g in imp],
              "block_recall": float(pairs["y"].sum() / tot), "pruned_recall": float(fp["y"].sum() / tot),
              "pruned_per_s1": fp.height / len(sub)}
    json.dump(report, open(f"{a.art_dir}/train_report.json", "w"), indent=1)
    fp.select("rid1", "rid2", "y", "p1", pl.Series("p2", p2)).write_parquet(f"{a.art_dir}/train_oof.parquet")
    log("train done", json.dumps({k: report[k] for k in ("stage1_rule", "stage2_rule", "ceiling")}))


def prune(f, cfg):
    r = pl.col("p1").rank("ordinal", descending=True).over("rid1")
    return f.filter((pl.col("p1") >= cfg["prune_p"]) & (r <= cfg["prune_k"]))


def predict(a):
    """Test inference, chunked + checkpointed: blocking chunks -> feature chunks -> stage-1 per
    chunk (only pruned rows kept) -> stage-2 on the pruned set (needs global per-record
    aggregates, which are small) -> decision rule -> outputs."""
    cfg = CFG
    rep = json.load(open(f"{a.art_dir}/train_report.json"))
    cache = f"{a.art_dir}/test_cache"
    s1, cand = load(a.art_dir, "test")
    log(f"test S1 {s1.height:,} ; pool {cand.height:,}")
    pairs = candidates(s1, cand, cfg, cache, f"{a.art_dir}/test_index")
    log(f"blocking pairs={pairs.height:,} ({pairs.height / s1.height:.1f}/S1)")
    files, ctx = features_chunked(pairs, s1, cand, cache)
    del pairs
    m1 = lgb.Booster(model_file=f"{a.art_dir}/stage1.txt")
    pdir = os.path.join(cache, "pruned"); os.makedirs(pdir, exist_ok=True)
    for i, fp in enumerate(files):
        path = os.path.join(pdir, f"pruned_{i:04d}.parquet")
        if os.path.exists(path):
            continue
        f = pl.read_parquet(fp).join(ctx, on=["rid1", "rid2"], how="left")
        f = f.with_columns(p1=pl.Series(m1.predict(f.select(rep["cols1"]).to_numpy().astype(np.float32))))
        f.filter(pl.col("p1") >= cfg["prune_p"]).write_parquet(path)
        log(f"  stage1 chunk {i + 1}/{len(files)}")
    del ctx
    # an S1's candidates can straddle two chunk files -> apply the per-S1 top-k after concatenation
    f = pl.read_parquet(os.path.join(pdir, "*.parquet"))
    f = f.filter(pl.col("p1").rank("ordinal", descending=True).over("rid1") <= cfg["prune_k"])
    fp = add_stage2(f, "p1")
    del f
    m2 = lgb.Booster(model_file=f"{a.art_dir}/stage2.txt")
    p2 = np.concatenate([m2.predict(fp.slice(st, 2_000_000).select(rep["cols2"]).to_numpy().astype(np.float32))
                         for st in range(0, fp.height, 2_000_000)])
    fp = fp.select("rid1", "rid2", "p1").with_columns(p2=pl.Series(p2))
    use = rep.get("use", "p2")
    rule = rep["stage2_rule" if use == "p2" else "stage1_rule"][1]
    p = fp[use].to_numpy()
    s1max = fp.select(pl.col(use).max().over("rid1"))[use].to_numpy()
    cmax = fp.select(pl.col(use).max().over("rid2"))[use].to_numpy()
    keep = decision_mask(p, s1max, cmax, rule["t"], rule["r"], rule["exclusive"])
    log(f"decision: scorer={use} rule={rule}")
    fp = fp.with_columns(keep=pl.Series(keep))
    fp.write_parquet(os.path.join(cache, "final_scores.parquet"))
    write_outputs(fp, s1, cand, a.out_dir)
    per_c = (fp.filter("keep").join(s1.select(pl.col("rid").alias("rid1"), "country_key"), on="rid1")
             .group_by("country_key").agg(pl.len().alias("matches"), pl.col("rid1").n_unique().alias("s1_with_match")))
    log("pred by country", per_c.to_dicts())
    log(f"candidates/S1={fp.height / s1.height:.2f} matches/S1={int(keep.sum()) / s1.height:.2f}")


def write_outputs(fp, s1, cand, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    ids = cand.select(pl.col("rid").alias("rid2"), pl.col("entity_id").alias("cid"))
    x = fp.select("rid1", "rid2", "p1", "keep").join(ids, on="rid2").sort(["rid1", "p1"], descending=[False, True])
    base = s1.select(pl.col("rid").alias("rid1"), pl.col("entity_id").alias("source1_entity_id"))
    for name, flt, header in (("candidate_pairs.tsv", pl.lit(True), "candidate_entity_ids"),
                              ("matching_results.tsv", pl.col("keep"), "matched_entity_ids")):
        agg = x.filter(flt).group_by("rid1", maintain_order=True).agg(pl.col("cid").unique(maintain_order=True).str.join(","))
        out = base.join(agg, on="rid1", how="left").sort("rid1").select(
            "source1_entity_id", pl.col("cid").fill_null("").alias(header))
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f"source1_entity_id\t{header}\n")
            for sid, lst in out.iter_rows():
                fh.write(f"{sid}\t{lst}\n")
        log(f"wrote {path} rows={out.height:,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "predict", "all"])
    ap.add_argument("--data-dir", default="dataset"); ap.add_argument("--art-dir", default="artifacts")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--train-s1", type=int, default=CFG["train_s1"], help="S1 entities used for training")
    a = ap.parse_args()
    CFG["train_s1"] = a.train_s1
    if a.mode in ("train", "all"):
        train(a)
    if a.mode in ("predict", "all"):
        predict(a)
