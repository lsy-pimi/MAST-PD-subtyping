# -*- coding: utf-8 -*-
"""
loso_main.py - Comparison of all feature families under the main protocol (LOSO + balanced LR) and the HC vs PD task

Background: all claims of the earlier submission rested on a stratified five-fold ExtraTrees protocol, whereas the
revised manuscript uses participant-level leave-one-subject-out (LOSO) + L2 LogisticRegression (balanced, C = 1.0).
This script completes the feature families that previously existed only under the ExtraTrees protocol under the **same LOSO protocol**, so that the main table is fully self-consistent:

  Task A (subtypes PIGD vs TD, n = 87)
    Spectral120 / Spectral30 / MAST-15 (K * band * 15 regions) / **microstate dynamics, 11 features** / **clinical variables**
    + the probability ensemble Ens30, with paired DeLong tests + 2000 stratified bootstraps, non-inferiority margin -0.05
  Task B (HC vs PD, n = 127)
    rest / walk / rest-and-walk feature-level fusion / walk-minus-rest difference, with the same statistics,
    answering two positive questions: whether the walking state outperforms rest, and whether fusion adds information

Leakage control is identical to loso_lib.py: templates are learned only on the GFP-peak maps of the training participants,
one participant is held out at a time, RobustScaler is fitted on the training fold, and the classifier hyper-parameters are fixed a priori (seed 42).
The MAST code path reuses loso_lib.fast_mast (the dynamic features are computed in the same window loop);
this was verified with a dedicated diagnostic script: the two implementations give bit-identical MAST vectors for the same template matrix.

Reproducibility (important): m31.learn_templates uses sklearn KMeans; under multi-threaded BLAS two calls on the same
input can differ at the 1e-8 level, and after LOSO amplification the AUC drifts in the third decimal
(rest MAST15: 0.6025 multi-threaded vs 0.6052 on a multi-threaded rerun). This script therefore pins the intra-op
thread count to 1 by default (R3_PIN_THREADS = 1); the numbers reported in the manuscript come from a single-threaded run.
To disable pinning, set R3_PIN_THREADS = 0 and note it in your records.

Output (does not overwrite loso_lib): results_nomuscle/loso_main/
  oof_sub_{cond}.csv      Task A, out-of-fold probability per participant (one column per feature family)
  oof_hcpd_{view}.csv     Task B, out-of-fold probability per participant
  subtype_summary.csv     Task A main table (AUC / CI / difference / DeLong / non-inferiority)
  hcpd_summary.csv        Task B main table
  subgroup_walk.csv       AUC stratified by UPDRS-III / sex / age / LEDD (LOSO)
Usage:
    python loso_main.py              # everything
    python loso_main.py --task sub   # Task A only
    python loso_main.py --task hcpd  # Task B only
"""
import os

# Must be set before numpy is imported, otherwise BLAS is already loaded with multiple threads
if os.environ.get("R3_PIN_THREADS", "1") == "1":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_v, "1")

import argparse
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

# sklearn 1.8 floods the log with deprecation warnings for penalty='l2' and with convergence warnings for small high-dimensional samples; neither affects the numbers
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

sys.path.insert(0, str(Path(__file__).parent))
from config import CLEAN_DATA_DIR, RESULT_DIR, setup_logger

_here = Path(__file__).parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, str(_here / name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m31 = _load("microstate_lib.py")        # learn_templates / backfit / BANDS / build_region_index
r2 = _load("loso_lib.py")                  # precompute / fast_mast / rel30_cols / delong / boot_delta_auc

logger = setup_logger("loso_main")
MS = CLEAN_DATA_DIR / "microstate_cache"
FE = CLEAN_DATA_DIR / "features"
OUT = RESULT_DIR / "loso_main"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
B = 2000
NI_MARGIN = -0.05
K = 4
NBANDS = len(m31.BANDS)
SF = 64
rng = np.random.default_rng(SEED)
PINNED = os.environ.get("OMP_NUM_THREADS") == "1"
logger.info(f"intra-op threads pinned={PINNED} "
            f"(OMP={os.environ.get('OMP_NUM_THREADS')}, "
            f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS')}, "
            f"MKL={os.environ.get('MKL_NUM_THREADS')})")

# Clinical variables (clinical baseline of Task A; missing values are imputed with the median)
CLIN_COLS = ["age", "sex", "disease_duration", "ledd", "moca",
             "updrs_part_iii", "updrs_total", "ctt"]


# ---------------------------------------------------------------- Features ----------
def dyn11_from_labels(labs, K, sf=SF):
    """Window label sequence -> [dwell(K), occupancy(K), self-transition(K)]; the caller keeps 11 of them.

    Consistent with Section 2.4.2 of the manuscript: no minimum-duration merging; clusters that never occur get dwell/occurrence 0.
    """
    n = len(labs)
    dwell = np.zeros(K)
    occ = np.zeros(K)
    tr = np.zeros((K, K))
    for k in range(K):
        m = (labs == k).astype(int)
        occ[k] = m.mean()
        d = np.diff(np.concatenate(([0], m, [0])))
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        if len(st):
            dwell[k] = float((en - st).mean() / sf)
    if n > 1:
        np.add.at(tr, (labs[:-1], labs[1:]), 1.0)
        rs = tr.sum(axis=1, keepdims=True)
        tr = tr / np.maximum(rs, 1e-12)
    return dwell, occ, np.diag(tr).copy()


def mast_and_dyn(s, cond, T, reg_idx, n_r):
    """One window loop producing both MAST (K * band * region) and the microstate dynamics (11 features, see the caller).

    The MAST part is line-by-line equivalent to loso_lib.fast_mast, which keeps it comparable with the stored loso_summary.
    """
    X, wins = r2.precompute(s, cond)
    W = len(wins)
    C = X.shape[1]
    rel = np.zeros((K, NBANDS, C), dtype=np.float64)
    dwell = np.zeros((W, K))
    occ = np.zeros((W, K))
    self_tr = np.zeros((W, K))
    for w in range(W):
        lab = m31.backfit(X[w], T)
        m = wins[w]
        for k in range(K):
            sel = lab == k
            if sel.sum() == 0:
                continue
            rel[k] += m[:, :, sel].mean(axis=-1)
        dwell[w], occ[w], self_tr[w] = dyn11_from_labels(lab, K)
    tot = rel.sum(axis=1, keepdims=True)
    rel = rel / np.maximum(tot, 1e-12)
    out = np.zeros((K, NBANDS, n_r))
    for ri in range(n_r):
        cols = [c for c in range(C) if reg_idx[c] == ri]
        if cols:
            out[:, :, ri] = rel[:, :, cols].mean(axis=-1)
    # Mean across windows (same definition as subject_features in the microstate 2 x 2 analysis)
    dyn = np.concatenate([dwell.mean(axis=0),
                          occ.mean(axis=0)[1:],          # drop one to avoid perfect collinearity
                          self_tr.mean(axis=0)])         # 4 self-transitions
    return out.reshape(-1), dyn.astype(float)


def load_sub_labels():
    """PIGD = 0, TD = 1 (as in the manuscript and the earlier submission); HC is not part of the subtype task."""
    return m31.load_labels()


def load_hcpd_labels():
    par = pd.read_csv(CLEAN_DATA_DIR / "participants_clean.tsv", sep="\t")
    return {r.participant_id: (1 if r.group == "PD" else 0) for r in par.itertuples()}


def clinical_matrix(pids):
    par = pd.read_csv(CLEAN_DATA_DIR / "participants_clean.tsv", sep="\t") \
        .set_index("participant_id")
    X = par.loc[[p for p in pids], CLIN_COLS].copy()
    # sex is coded 'M'/'F' in the raw table; encode before converting to numeric
    if "sex" in X.columns:
        X["sex"] = X["sex"].map({"M": 1, "F": 0}).fillna(X["sex"])
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    return X.values.astype(float)


def fit_predict_lr(Xtr, Xte, ytr, seed=SEED):
    """One LOSO fold: fit RobustScaler + L2-LR on the training participants and return the positive-class probability of the held-out participant."""
    sc = RobustScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l2", C=1.0, class_weight="balanced",
                             max_iter=5000, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    pr = clf.predict_proba(sc.transform(Xte))
    return float(pr[0, list(clf.classes_).index(1)])


# ---------------------------------------------------------------- Statistics ----------
def auc_ci(y, s, b=B):
    """95% percentile bootstrap CI of the AUC from 2000 stratified resamples."""
    ok = ~np.isnan(s)
    y, s = np.asarray(y)[ok], np.asarray(s)[ok]
    pt = roc_auc_score(y, s)
    ip, in_ = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = np.empty(b)
    for i in range(b):
        ii = np.concatenate([rng.choice(ip, len(ip), True), rng.choice(in_, len(in_), True)])
        vals[i] = roc_auc_score(y[ii], s[ii])
    return float(pt), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired(y, s_new, s_ref, name_map, b=B):
    """Paired DeLong test of s_new vs s_ref + bootstrap of the AUC difference + non-inferiority decision."""
    ok = ~np.isnan(s_new) & ~np.isnan(s_ref)
    yy = np.asarray(y)[ok]
    _, p, _ = r2.delong(np.asarray(s_new)[ok], np.asarray(s_ref)[ok], yy)
    d_pt, d_lo, d_hi = r2.boot_delta_auc(np.asarray(s_new)[ok], np.asarray(s_ref)[ok], yy, b=b)
    return {
        "comparison": name_map,
        "dAUC": round(d_pt, 4),
        "CI95": f"[{d_lo:.3f},{d_hi:.3f}]",
        "DeLong_p": round(float(p), 4),
        "NI_vs_ref(margin -0.05)": bool(d_lo > NI_MARGIN),
    }


# ---------------------------------------------------------------- Task A ----------
def run_subtype(views=("rest", "walk"), smoke=0):
    reg_idx, reg_names = m31.build_region_index()
    n_r = len(reg_names)
    ymap = load_sub_labels()
    rel30 = r2.rel30_cols()

    sp = {}
    for cond in views:
        df = pd.read_csv(FE / f"features_{cond}.tsv", sep="\t").set_index("participant_id")
        sp[cond] = {pid: df.loc[pid].values.astype(float) for pid in df.index}

    subs = sorted(s for s in ymap if s in sp["rest"] and s in sp["walk"]
                  and (MS / f"{s}.npz").exists())
    if smoke:
        subs = subs[:smoke]
    n = len(subs)
    yv = np.array([ymap[s] for s in subs])
    logger.info(f"[Task A] PIGD vs TD  LOSO n={n}  (PIGD={int((yv == 0).sum())}, TD={int((yv == 1).sum())})")

    clin = clinical_matrix(subs)
    rows = []
    for cond in views:
        r2._CACHE.clear()
        for s in subs:
            r2.precompute(s, cond)

        s120 = np.full(n, np.nan)
        s30 = np.full(n, np.nan)
        mast = np.full(n, np.nan)
        dyn = np.full(n, np.nan)

        for te in range(n):
            te_s = subs[te]
            tr_s = [subs[i] for i in range(n) if i != te]
            maps = []
            for s in tr_s:
                d = np.load(str(MS / f"{s}.npz"))
                if len(d[f"{cond}_maps"]):
                    maps.append(d[f"{cond}_maps"])
            T = m31.learn_templates(np.vstack(maps), K, SEED)

            f_tr = {"s120": [], "s30": [], "mast": [], "dyn": []}
            ytr = []
            for s in tr_s:
                full = sp[cond][s]
                f_tr["s120"].append(full)
                f_tr["s30"].append(full[rel30])
                mv, dv = mast_and_dyn(s, cond, T, reg_idx, n_r)
                f_tr["mast"].append(mv)
                f_tr["dyn"].append(dv)
                ytr.append(ymap[s])
            ytr = np.array(ytr)

            te_full = sp[cond][te_s]
            mv, dv = mast_and_dyn(te_s, cond, T, reg_idx, n_r)
            s120[te] = fit_predict_lr(np.array(f_tr["s120"]), te_full.reshape(1, -1), ytr)
            s30[te] = fit_predict_lr(np.array(f_tr["s30"]), te_full[rel30].reshape(1, -1), ytr)
            mast[te] = fit_predict_lr(np.array(f_tr["mast"]), mv.reshape(1, -1), ytr)
            dyn[te] = fit_predict_lr(np.array(f_tr["dyn"]), dv.reshape(1, -1), ytr)
            if te % 25 == 0:
                logger.info(f"  [{cond}] fold {te}/{n}")

        ens30 = (s30 + mast) / 2
        oof = pd.DataFrame({"participant_id": subs, "y": yv,
                            "Spectral120": s120, "Spectral30": s30,
                            "MAST15": mast, "MicroDyn11": dyn,
                            "Ens30_MAST": ens30})
        oof.to_csv(OUT / f"oof_sub_{cond}.csv", index=False)

        fams = {"Spectral120": s120, "Spectral30": s30, "MAST15": mast,
                "MicroDyn11": dyn, "Ens30_MAST": ens30}
        for name, sc in fams.items():
            a, lo, hi = auc_ci(yv, sc)
            rows.append({"task": "PIGD_vs_TD", "condition": cond, "family": name,
                         "n": int((~np.isnan(sc)).sum()), "AUC": round(a, 4),
                         "CI95": f"[{lo:.3f},{hi:.3f}]"})
            logger.info(f"  [{cond}] {name:<13} AUC={a:.4f} [{lo:.3f},{hi:.3f}]")

        # Paired comparison with the strongest spectral baseline (non-inferiority test)
        for ref in ("Spectral30", "Spectral120"):
            for tgt in ("MAST15", "MicroDyn11", "Ens30_MAST"):
                if tgt == ref:
                    continue
                rec = {"task": "PIGD_vs_TD", "condition": cond, "family": tgt}
                rec.update(paired(yv, fams[tgt], fams[ref], f"{tgt} vs {ref}"))
                rows.append(rec)

    # Clinical baseline and EEG + clinical (same LOSO-LR, participant-level features, condition-independent)
    ytr_all = yv
    sc_clin = np.full(n, np.nan)
    for te in range(n):
        tr = [i for i in range(n) if i != te]
        sc_clin[te] = fit_predict_lr(clin[tr], clin[[te]], ytr_all[tr])
    a, lo, hi = auc_ci(ytr_all, sc_clin)
    rows.append({"task": "PIGD_vs_TD", "condition": "clinical", "family": "Clinical8",
                 "n": n, "AUC": round(a, 4), "CI95": f"[{lo:.3f},{hi:.3f}]"})
    logger.info(f"  [clinical] Clinical8 AUC={a:.4f} [{lo:.3f},{hi:.3f}]")
    pd.DataFrame({"participant_id": subs, "y": yv, "Clinical8": sc_clin}) \
        .to_csv(OUT / "oof_sub_clinical.csv", index=False)

    # rest vs walk condition effect (paired within participant)
    o_r = pd.read_csv(OUT / "oof_sub_rest.csv")
    o_w = pd.read_csv(OUT / "oof_sub_walk.csv")
    for f in ("Spectral120", "Spectral30", "MAST15", "MicroDyn11"):
        rec = {"task": "PIGD_vs_TD", "condition": "walk-minus-rest", "family": f}
        rec.update(paired(o_r["y"].values, o_w[f].values, o_r[f].values, f"{f} walk vs rest"))
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "subtype_summary.csv", index=False)
    logger.info("\n" + df.to_string(index=False))
    return df


# ---------------------------------------------------------------- Task B ----------
def run_hcpd(smoke=0):
    """HC vs PD: rest / walk / rest-and-walk fusion / walk-minus-rest difference, same LOSO-LR protocol."""
    reg_idx, reg_names = m31.build_region_index()
    n_r = len(reg_names)
    ymap = load_hcpd_labels()
    rel30 = r2.rel30_cols()

    feats = {}
    for v in ("rest", "walk", "diff"):
        df = pd.read_csv(FE / f"features_{v}.tsv", sep="\t").set_index("participant_id")
        feats[v] = {pid: df.loc[pid].values.astype(float) for pid in df.index}

    subs = sorted(s for s in ymap if s in feats["rest"] and s in feats["walk"]
                  and (MS / f"{s}.npz").exists())
    if smoke:
        subs = subs[:smoke]
    n = len(subs)
    yv = np.array([ymap[s] for s in subs])
    logger.info(f"[Task B] HC vs PD  LOSO n={n}  (PD={int((yv == 1).sum())}, HC={int((yv == 0).sum())})")

    views = {"S120_rest": ("rest", "s120"), "S30_rest": ("rest", "s30"),
             "S120_walk": ("walk", "s120"), "S30_walk": ("walk", "s30"),
             "S30_concat": ("concat", "s30"), "S120_concat": ("concat", "s120"),
             "S30_diff": ("diff", "s30"), "S120_diff": ("diff", "s120")}
    store = {k: np.full(n, np.nan) for k in views}

    # ---- Single conditions rest / walk (MAST / dynamics need fold-internal templates) ----
    for cond in ("rest", "walk"):
        r2._CACHE.clear()
        for s in subs:
            r2.precompute(s, cond)
        mast = np.full(n, np.nan)
        dyn = np.full(n, np.nan)
        for te in range(n):
            tr = [i for i in range(n) if i != te]
            maps = []
            for i in tr:
                d = np.load(str(MS / f"{subs[i]}.npz"))
                if len(d[f"{cond}_maps"]):
                    maps.append(d[f"{cond}_maps"])
            T = m31.learn_templates(np.vstack(maps), K, SEED)
            Xf120, Xf30, Xm, Xd, ytr = [], [], [], [], []
            for i in tr:
                s = subs[i]
                full = feats[cond][s]
                Xf120.append(full)
                Xf30.append(full[rel30])
                mv, dv = mast_and_dyn(s, cond, T, reg_idx, n_r)
                Xm.append(mv)
                Xd.append(dv)
                ytr.append(yv[i])
            ytr = np.array(ytr)
            te_full = feats[cond][subs[te]]
            mv, dv = mast_and_dyn(subs[te], cond, T, reg_idx, n_r)
            store[f"S120_{cond}"][te] = fit_predict_lr(np.array(Xf120), te_full.reshape(1, -1), ytr)
            store[f"S30_{cond}"][te] = fit_predict_lr(np.array(Xf30), te_full[rel30].reshape(1, -1), ytr)
            mast[te] = fit_predict_lr(np.array(Xm), mv.reshape(1, -1), ytr)
            dyn[te] = fit_predict_lr(np.array(Xd), dv.reshape(1, -1), ytr)
            if te % 25 == 0:
                logger.info(f"  [{cond}] fold {te}/{n}")
        store[f"MAST15_{cond}"] = mast
        store[f"MicroDyn11_{cond}"] = dyn
        views[f"MAST15_{cond}"] = (cond, "mast")
        views[f"MicroDyn11_{cond}"] = (cond, "dyn")

    # ---- Feature-level fusion (rest and walk) and the difference view: no templates needed, purely participant-level ----
    for te in range(n):
        tr = [i for i in range(n) if i != te]
        for dim, tag in (("s30", rel30), ("s120", slice(None))):
            Xtr = np.array([np.concatenate([feats["rest"][subs[i]][tag],
                                            feats["walk"][subs[i]][tag]]) for i in tr])
            Xte = np.concatenate([feats["rest"][subs[te]][tag],
                                  feats["walk"][subs[te]][tag]]).reshape(1, -1)
            store[f"{'S30' if dim == 's30' else 'S120'}_concat"][te] = \
                fit_predict_lr(Xtr, Xte, yv[tr])
            Xtr2 = np.array([feats["diff"][subs[i]][tag] for i in tr])
            Xte2 = feats["diff"][subs[te]][tag].reshape(1, -1)
            store[f"{'S30' if dim == 's30' else 'S120'}_diff"][te] = \
                fit_predict_lr(Xtr2, Xte2, yv[tr])

    oof = pd.DataFrame({"participant_id": subs, "y": yv, **store})
    oof.to_csv(OUT / "oof_hcpd.csv", index=False)

    rows = []
    for name, sc in store.items():
        a, lo, hi = auc_ci(yv, sc)
        rows.append({"task": "HC_vs_PD", "family": name, "AUC": round(a, 4),
                     "CI95": f"[{lo:.3f},{hi:.3f}]"})
        logger.info(f"  {name:<16} AUC={a:.4f} [{lo:.3f},{hi:.3f}]")

    # Key pairings: walk vs rest (same participants), concat vs walk, concat vs rest
    pairs = [("S120_walk", "S120_rest"), ("S30_walk", "S30_rest"),
             ("MAST15_walk", "MAST15_rest"), ("MicroDyn11_walk", "MicroDyn11_rest"),
             ("S30_concat", "S30_walk"), ("S30_concat", "S30_rest"),
             ("S120_concat", "S120_walk"), ("S120_concat", "S120_rest"),
             ("S120_concat", "S120_diff")]
    for new, ref in pairs:
        rec = {"task": "HC_vs_PD", "family": new}
        rec.update(paired(yv, store[new], store[ref], f"{new} vs {ref}"))
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "hcpd_summary.csv", index=False)
    logger.info("\n" + df.to_string(index=False))
    return df


# ---------------------------------------------------------------- Subgroups ----------
def run_subgroups():
    """Stratified AUC by UPDRS-III / sex / age / LEDD (LOSO out-of-fold, descriptive, no retraining)."""
    par = pd.read_csv(CLEAN_DATA_DIR / "participants_clean.tsv", sep="\t") \
        .set_index("participant_id")
    rows = []
    for cond in ("rest", "walk"):
        f = OUT / f"oof_sub_{cond}.csv"
        if not f.exists():
            continue
        oof = pd.read_csv(f).set_index("participant_id")
        df = par.loc[oof.index, ["age", "sex", "ledd", "updrs_part_iii"]].copy()
        df[["age", "ledd", "updrs_part_iii"]] = df[["age", "ledd", "updrs_part_iii"]] \
            .apply(pd.to_numeric, errors="coerce")
        u = df["updrs_part_iii"]
        cuts = {
            "sex_M": df["sex"] == "M", "sex_F": df["sex"] == "F",
            "UPDRS3<=median": u <= u.median(), "UPDRS3>median": u > u.median(),
            "age<=median": df["age"] <= df["age"].median(),
            "age>median": df["age"] > df["age"].median(),
            "LEDD<=median": df["ledd"] <= df["ledd"].median(),
            "LEDD>median": df["ledd"] > df["ledd"].median(),
        }
        for gname, mask in cuts.items():
            y = oof["y"].values[mask.values]
            if len(np.unique(y)) < 2 or mask.sum() < 15:
                continue
            rec = {"condition": cond, "subgroup": gname, "n": int(mask.sum()),
                   "n_pos": int(y.sum())}
            for fam in ("Spectral120", "Spectral30", "MAST15", "MicroDyn11"):
                a, lo, hi = auc_ci(y, oof[fam].values[mask.values])
                rec[f"AUC_{fam}"] = round(a, 4)
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "subgroup_walk.csv", index=False)
    logger.info("\n" + df.to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["sub", "hcpd", "all"], default="all")
    ap.add_argument("--smoke", type=int, default=0,
                    help="use only the first N participants for a quick self-check (results not for the manuscript)")
    args = ap.parse_args()
    if args.task in ("sub", "all"):
        run_subtype(smoke=args.smoke)
    if args.task in ("hcpd", "all"):
        run_hcpd(smoke=args.smoke)
    if args.task in ("sub", "all") and not args.smoke:
        run_subgroups()


if __name__ == "__main__":
    main()
