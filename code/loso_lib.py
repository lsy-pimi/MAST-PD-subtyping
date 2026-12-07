# -*- coding: utf-8 -*-
"""
R2-LOSO — Subject-level features under Leave-One-Subject-Out CV (optimized).

Protocol (per user decision):
  - Granularity: per-subject aggregated feature vectors (no window-level rows).
  - CV: LeaveOneOut over subjects; all features of the held-out subject are
        excluded from training (no subject leakage).
  - Classifier: LogisticRegression, L2, class_weight=balanced, C=1.0 fixed
        (no in-fold tuning), random_state=42; RobustScaler fit on training only.
  - Microstate K=4 templates learned from training subjects' maps only, then
        projected onto the held-out subject.
  - Statistics unchanged: paired DeLong + 2000 stratified paired bootstrap,
        non-inferiority margin -0.05.

Speed: per-subject band power is filtered once and cached; each LOSO fold only
re-labels segments under that fold's templates and pools (no repeated filtfilt).
Outputs to RESULT_DIR/loso_lib/ (does NOT overwrite r2_noninferiority).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import CLEAN_DATA_DIR, RESULT_DIR, setup_logger

_spec = importlib.util.spec_from_file_location(
    "m31", str(Path(__file__).parent / "microstate_lib.py"))
m31 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m31)

logger = setup_logger("loso_lib")
MS = CLEAN_DATA_DIR / "microstate_cache"
FE = CLEAN_DATA_DIR / "features"
SEED = 42
B = 2000
NI_MARGIN = -0.05
K = 4
rng = np.random.default_rng(SEED)
NBANDS = 5
BAND_EDGES = list(m31.BANDS.values())  # 4 microstate bands


def rel30_cols():
    cols = []
    for b in range(6):
        cols += [20 * b + 5 + j for j in range(NBANDS)]
    return cols


# ---------- cached per-subject filtered band power ----------
_CACHE = {}


def precompute(s, cond):
    key = (s, cond)
    if key in _CACHE:
        return _CACHE[key]
    d = np.load(str(MS / f"{s}.npz"))
    X = d[f"{cond}_data"].astype(np.float32)
    W, C, Tt = X.shape
    nb = len(BAND_EDGES)
    wins = []
    for w in range(W):
        xw = X[w]
        pw = np.stack([m31._bandpass(xw, lo, hi) ** 2
                       for lo, hi in BAND_EDGES], axis=0)  # (nb, C, Tt)
        wins.append(pw.astype(np.float32))
    _CACHE[key] = (X, wins)
    return X, wins


def fast_mast(s, cond, T, reg_idx, n_r):
    X, wins = precompute(s, cond)
    W = len(wins)
    nb = len(BAND_EDGES)
    C = X.shape[1]
    rel = np.zeros((K, nb, C), dtype=np.float64)
    for w in range(W):
        lab = m31.backfit(X[w], T)
        pw = wins[w]
        for k in range(K):
            m = lab == k
            if m.sum() == 0:
                continue
            rel[k] += pw[:, :, m].mean(axis=-1)
    tot = rel.sum(axis=1, keepdims=True)
    rel = rel / np.maximum(tot, 1e-12)
    out = np.zeros((K, nb, n_r))
    for ri in range(n_r):
        cols = [c for c in range(C) if reg_idx[c] == ri]
        if cols:
            out[:, :, ri] = rel[:, :, cols].mean(axis=-1)
    return out.reshape(-1)


# ---------- paired DeLong ----------
def _components(scores, y):
    pos = scores[y == 1]
    neg = scores[y == 0]
    X = np.array([(neg < p).mean() for p in pos])
    Y = np.array([(pos > n).mean() for n in neg])
    return X, Y


def delong(scores_a, scores_b, y):
    Xa, Ya = _components(scores_a, y)
    Xb, Yb = _components(scores_b, y)
    X = np.column_stack([Xa, Xb])
    Y = np.column_stack([Ya, Yb])
    m, n = X.shape[0], Y.shape[0]
    SX = np.cov(X, rowvar=False, ddof=1)
    SY = np.cov(Y, rowvar=False, ddof=1)
    Sigma = SX / m + SY / n
    auc = np.array([Xa.mean(), Xb.mean()])
    var = Sigma[0, 0] + Sigma[1, 1] - 2 * Sigma[0, 1]
    z = (auc[0] - auc[1]) / np.sqrt(max(var, 1e-12))
    p = 2 * (1 - norm.cdf(abs(z)))
    return auc, float(p), float(var)


def boot_delta_auc(s_a, s_b, y, b=B):
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    deltas = np.empty(b)
    for i in range(b):
        ip = rng.choice(idx_pos, size=len(idx_pos), replace=True)
        in_ = rng.choice(idx_neg, size=len(idx_neg), replace=True)
        ii = np.concatenate([ip, in_])
        deltas[i] = roc_auc_score(y[ii], s_a[ii]) - roc_auc_score(y[ii], s_b[ii])
    point = roc_auc_score(y, s_a) - roc_auc_score(y, s_b)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def fit_predict_lr(Xtr, Xte, ytr, seed=SEED):
    sc = RobustScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l2", C=1.0, class_weight="balanced",
                             max_iter=5000, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    pr = clf.predict_proba(sc.transform(Xte))
    return float(pr[0, list(clf.classes_).index(1)])


def main():
    reg_idx, reg_names = m31.build_region_index()
    n_r = len(reg_names)
    ymap = m31.load_labels()

    sp = {}
    for cond in ("rest", "walk"):
        df = pd.read_csv(FE / f"features_{cond}.tsv", sep="\t").set_index("participant_id")
        sp[cond] = {pid: df.loc[pid].values.astype(float) for pid in df.index}

    subs = sorted(s for s in ymap
                  if s in sp["rest"] and s in sp["walk"]
                  and (MS / f"{s}.npz").exists())
    n = len(subs)
    logger.info(f"LOSO n={n}")

    rel30 = rel30_cols()
    out_dir = RESULT_DIR / "loso_lib"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for cond in ("rest", "walk"):
        _CACHE.clear()
        s120 = np.full(n, np.nan)
        s30 = np.full(n, np.nan)
        mast = np.full(n, np.nan)

        # precompute filtered band power for all subjects once
        for s in subs:
            precompute(s, cond)

        for te_pos in range(n):
            te_s = subs[te_pos]
            tr_s = [subs[i] for i in range(n) if i != te_pos]

            maps = []
            for s in tr_s:
                d = np.load(str(MS / f"{s}.npz"))
                if f"{cond}_maps" in d and len(d[f"{cond}_maps"]):
                    maps.append(d[f"{cond}_maps"])
            T = m31.learn_templates(np.vstack(maps), K, SEED)

            X120tr, X30tr, Xmtr, Ytr = [], [], [], []
            for s in tr_s:
                X120tr.append(sp[cond][s])
                X30tr.append(sp[cond][s][rel30])
                Xmtr.append(fast_mast(s, cond, T, reg_idx, n_r))
                Ytr.append(ymap[s])
            Ytr = np.array(Ytr)

            x120te = sp[cond][te_s].reshape(1, -1)
            x30te = sp[cond][te_s][rel30].reshape(1, -1)
            xmte = fast_mast(te_s, cond, T, reg_idx, n_r).reshape(1, -1)

            s120[te_pos] = fit_predict_lr(np.array(X120tr), x120te, Ytr)
            s30[te_pos] = fit_predict_lr(np.array(X30tr), x30te, Ytr)
            mast[te_pos] = fit_predict_lr(np.array(Xmtr), xmte, Ytr)

        yv = np.array([ymap[s] for s in subs])
        ok = ~np.isnan(mast)
        common = ~np.isnan(s120) & ~np.isnan(s30) & ~np.isnan(mast)
        ens30 = (s30 + mast) / 2
        ens120 = (s120 + mast) / 2

        oof = pd.DataFrame({
            "participant_id": subs, "y": yv,
            "Spectral120": s120, "Spectral30": s30, "MAST15": mast,
            "Ens30_MAST": ens30, "Ens120_MAST": ens120,
        })
        oof.to_csv(out_dir / f"oof_{cond}.csv", index=False)

        def auc(v):
            m = ~np.isnan(v)
            return roc_auc_score(yv[m], v[m])

        a120, a30, am = auc(s120), auc(s30), auc(mast)
        ae30, ae120 = auc(ens30), auc(ens120)

        _, p_dl, _ = delong(mast[ok], s30[ok], yv[ok])
        d_pt, d_lo, d_hi = boot_delta_auc(mast[ok], s30[ok], yv[ok])
        ni30 = d_lo > NI_MARGIN
        _, p_dl2, _ = delong(mast[ok], s120[ok], yv[ok])
        d2_pt, d2_lo, d2_hi = boot_delta_auc(mast[ok], s120[ok], yv[ok])
        ni120 = d2_lo > NI_MARGIN
        e_pt, e_lo, e_hi = boot_delta_auc(ens30[common], s30[common], yv[common])

        rows.append({
            "condition": cond, "n": int(ok.sum()), "cv": "LOSO",
            "classifier": "LR-balanced-L2-C1",
            "AUC_Spectral120": round(a120, 4), "AUC_Spectral30": round(a30, 4),
            "AUC_MAST15": round(am, 4), "AUC_Ens30_MAST": round(ae30, 4),
            "AUC_Ens120_MAST": round(ae120, 4),
            "dMAST_minus_S30": round(d_pt, 4), "CI95": f"[{d_lo:.3f},{d_hi:.3f}]",
            "DeLong_p_MAST_vs_S30": round(p_dl, 4), "NI_vs_S30(margin -0.05)": ni30,
            "dMAST_minus_S120": round(d2_pt, 4), "CI95_120": f"[{d2_lo:.3f},{d2_hi:.3f}]",
            "DeLong_p_MAST_vs_S120": round(p_dl2, 4), "NI_vs_S120": ni120,
            "dEns30_minus_S30": round(e_pt, 4), "CI95_ens": f"[{e_lo:.3f},{e_hi:.3f}]",
        })
        logger.info(f"[{cond}] S120={a120:.4f} S30={a30:.4f} MAST={am:.4f} "
                    f"Ens30={ae30:.4f} | d(MAST-S30)={d_pt:.4f} "
                    f"[{d_lo:.3f},{d_hi:.3f}] DeLong p={p_dl:.4f} NI={ni30}")

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "loso_summary.csv", index=False)
    logger.info("\n" + res.to_string(index=False))


if __name__ == "__main__":
    main()
