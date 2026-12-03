"""
metrics.py - the exact leaderboard metric and the decision-rule search.

F0.5 is computed PER Source-1 entity and macro-averaged over ALL S1 entities:
  no true matches & empty prediction -> 1.0 ; no true matches & any prediction -> 0.0
  otherwise F0.5 = 1.25 P R / (0.25 P + R)  (0 when there is no true positive)
"""
import numpy as np


def f05_entity(tp, npred, ngt):
    tp, npred, ngt = (np.asarray(x, dtype=np.float64) for x in (tp, npred, ngt))
    f = np.zeros_like(tp)
    single = ngt == 0
    f[single] = (npred[single] == 0)
    ok = (~single) & (tp > 0)
    p = tp[ok] / npred[ok]
    r = tp[ok] / ngt[ok]
    f[ok] = 1.25 * p * r / (0.25 * p + r)
    return f


def macro_from_mask(keep, y, s1_idx, ngt):
    """keep/y: per candidate pair; s1_idx: dense 0..n-1 S1 index; ngt: true matches per S1."""
    n = len(ngt)
    tp = np.bincount(s1_idx, weights=(keep & y).astype(np.float64), minlength=n)
    npred = np.bincount(s1_idx, weights=keep.astype(np.float64), minlength=n)
    return f05_entity(tp, npred, ngt).mean()


def decision_mask(p, s1max, cmax, t, r, exclusive):
    """Keep a pair if p >= t, p >= r * (best p of its S1) and, if exclusive, the pair is the
    best-scoring S1 for that S2/S3 record (each record belongs to at most one S1)."""
    keep = (p >= t) & (p >= r * s1max)
    if exclusive:
        keep &= p >= cmax - 1e-9
    return keep


def tune(p, y, s1_idx, c_idx, ngt, log=print):
    p = np.asarray(p, np.float64); y = np.asarray(y, bool)
    s1max = np.zeros(len(ngt)); np.maximum.at(s1max, s1_idx, p); s1max = s1max[s1_idx]
    cmax = np.zeros(c_idx.max() + 1); np.maximum.at(cmax, c_idx, p); cmax = cmax[c_idx]
    best = (-1.0, None)
    for exclusive in (True, False):
        for r in (0.0, 0.2, 0.4, 0.6):
            for t in np.round(np.arange(0.20, 0.90, 0.02), 3):
                s = macro_from_mask(decision_mask(p, s1max, cmax, t, r, exclusive), y, s1_idx, ngt)
                if s > best[0]:
                    best = (float(s), {"t": float(t), "r": float(r), "exclusive": bool(exclusive)})
    log(f"  [decide] best macro-F0.5={best[0]:.5f} rule={best[1]}")
    return best
