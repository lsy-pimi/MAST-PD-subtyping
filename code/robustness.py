# -*- coding: utf-8 -*-
"""
robustness.py - Three robustness checks before submitting the new main claim (condition x task interaction)

Background: the main protocol is LOSO + balanced L2-LR (loso_main.py). The stored numbers show
  Task A, PIGD vs TD : Spectral120  rest 0.482 -> walk 0.701  (+0.219, p = 0.0012)
  Task B, HC vs PD   : Spectral120  rest 0.739 -> walk 0.706  (-0.033, p = 0.60)
i.e. the best condition reverses with the task. This is the new backbone of the argument, so three predictable reviewer objections have to be closed:

  (1) stab: rest = 0.482 is below chance; is this just noise or regularisation sensitivity of an LR fitted on 120 features
           and few participants?  -> C grid x several seeds x label-permutation test (same LOSO protocol)
  (2) win: the number of walk windows ranges from 2 to 297 and 15 participants differ by more than 10 windows between
           conditions; is the condition gain due to the amount of data?  -> window-count-matched subsampling + Spearman correlation of score and window count
  (3) ladder: does the interaction hold only under the strict protocol?
           -> three-level protocol ladder on the same features: window-level random split (leaky) / participant-level 5-fold / LOSO

Only participant-level spectral features are used (Spectral120 / Spectral30), without MAST or microstate dynamics:
these two families need no fold-internal templates, are cheap to compute and are exactly the families carrying the interaction.
For (3) the window-level features are produced by the same extraction functions as in features.py, with a self-check that the mean
across windows equals the stored participant-level feature row, so that all three tiers use an identical feature definition.

Output: results_nomuscle/robustness/
  stab_Cgrid.csv      (1) LOSO AUC for each C x seed x task x condition x feature family
  stab_perm.csv       (1) permutation test: observed AUC, quantile in the permutation null distribution, two-sided p
  win_subject.tsv     (2) window count and out-of-fold score per participant (merged table, for checking)
  win_subset.csv      (2) LOSO AUC of each matched subsample and the paired walk-minus-rest test
  ladder.csv          (3) AUC of the three-level protocol ladder
Usage:
  python robustness.py                      # run all three
  python robustness.py --part stab,win      # run only two of them
  python robustness.py --perm 100           # fewer permutations (default 200)
  python robustness.py --rebuild-wfeat      # force recomputation of the window-level feature cache
"""
import os

if os.environ.get("R3_PIN_THREADS", "1") == "1":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_v, "1")

import argparse
import importlib.util
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

sys.path.insert(0, str(Path(__file__).parent))
from config import CLEAN_DATA_DIR, FEATURES_DIR, QC_DIR, RESULT_DIR, setup_logger

_here = Path(__file__).parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, str(_here / name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


d02 = _load("features.py")     # window-level feature functions / load_participant_cache / to_microvolt
m31 = _load("microstate_lib.py")  # load_labels (PIGD/TD)
r2 = _load("loso_lib.py")            # rel30_cols / delong / boot_delta_auc

logger = setup_logger("robustness")
MS = CLEAN_DATA_DIR / "microstate_cache"
FE = FEATURES_DIR
WF = FE / "window_feats"
OUT = RESULT_DIR / "robustness"
OUT.mkdir(parents=True, exist_ok=True)
WF.mkdir(parents=True, exist_ok=True)

SEED = 42
B = 2000
NI_MARGIN = -0.05
SF = 64
rng = np.random.default_rng(SEED)


# ---------------------------------------------------------------- Data ----------
def load_features(cond):
    df = pd.read_csv(FE / f"features_{cond}.tsv", sep="\t").set_index("participant_id")
    return {pid: df.loc[pid].values.astype(float) for pid in df.index}, list(df.columns)


def tasks(smoke=0):
    """Participant sets and labels of the two tasks, selected exactly as in loso_main."""
    sp_r, cols = load_features("rest")
    sp_w, _ = load_features("walk")
    ymap_sub = m31.load_labels()
    par = pd.read_csv(CLEAN_DATA_DIR / "participants_clean.tsv", sep="\t")
    ymap_hc = {r.participant_id: (1 if r.group == "PD" else 0) for r in par.itertuples()}

    def pick(ymap):
        s = sorted(x for x in ymap if x in sp_r and x in sp_w and (MS / f"{x}.npz").exists())
        if smoke:
            s = s[:smoke]
        return s, np.array([ymap[x] for x in s])

    sub_s, y_sub = pick(ymap_sub)
    sub_h, y_hc = pick(ymap_hc)
    return {"PIGD_vs_TD": (sub_s, y_sub), "HC_vs_PD": (sub_h, y_hc)}, sp_r, sp_w, cols


def rel30():
    return r2.rel30_cols()


def loso_score(X, y, C=1.0, seed=SEED):
    """Participant-level leave-one-out -> one out-of-fold probability per participant (RobustScaler fitted inside the fold, as in the main protocol)."""
    n = len(y)
    s = np.full(n, np.nan)
    for te in range(n):
        tr = [i for i in range(n) if i != te]
        if len(np.unique(y[tr])) < 2:          # single class in the training fold (happens in small smoke tests); fold not counted
            continue
        sc = RobustScaler().fit(X[tr])
        clf = LogisticRegression(penalty="l2", C=C, class_weight="balanced",
                                 max_iter=5000, random_state=seed)
        clf.fit(sc.transform(X[tr]), y[tr])
        pr = clf.predict_proba(sc.transform(X[[te]]))
        s[te] = pr[0, list(clf.classes_).index(1)]
    return s


def auc(scr, y):
    ok = ~np.isnan(scr)
    if ok.sum() < 4 or len(np.unique(np.asarray(y)[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(np.asarray(y)[ok], np.asarray(scr)[ok]))


# ---------------------------------------------------------------- (1) stab ----------
def part_stab(perm_n, smoke=0):
    tasks_map, sp_r, sp_w, _ = tasks(smoke)
    C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    SEED_GRID = [0, 1, 7, 42, 2025]
    fams = {"Spectral120": slice(None), "Spectral30": rel30()}

    rows, prows = [], []
    for tname, (subs, y) in tasks_map.items():
        if len(np.unique(y)) < 2:
            logger.warning(f"  [{tname}] only one class in the labels, skipped")
            continue
        for cond, sp in (("rest", sp_r), ("walk", sp_w)):
            X_all = np.array([sp[s] for s in subs])
            for fname, tag in fams.items():
                X = X_all[:, tag]
                for C in C_GRID:
                    s = loso_score(X, y, C=C)
                    a = auc(s, y)
                    row = {"task": tname, "condition": cond, "family": fname,
                           "axis": "C", "level": C, "seed": SEED,
                           "n": len(y), "AUC": round(a, 4)}
                    if C == 1.0:
                        row["NI_vs_0.5"] = bool(a > 0.5)
                    rows.append(row)
                for sd in SEED_GRID:
                    s = loso_score(X, y, C=1.0, seed=sd)
                    rows.append({"task": tname, "condition": cond, "family": fname,
                                 "axis": "seed", "level": sd, "seed": sd,
                                 "n": len(y), "AUC": round(auc(s, y), 4)})

                # Permutation test: shuffle the labels and rerun the same LOSO protocol
                s_obs = loso_score(X, y, C=1.0)
                a_obs = auc(s_obs, y)
                null = np.empty(perm_n)
                t0 = time.time()
                for i in range(perm_n):
                    yp = rng.permutation(y)
                    null[i] = auc(loso_score(X, yp, C=1.0), yp)
                d = np.abs(null - 0.5) >= abs(a_obs - 0.5)
                prows.append({"task": tname, "condition": cond, "family": fname,
                              "n": len(y), "AUC_obs": round(a_obs, 4),
                              "null_mean": round(float(null.mean()), 4),
                              "null_sd": round(float(null.std()), 4),
                              "null_q025": round(float(np.percentile(null, 2.5)), 4),
                              "null_q975": round(float(np.percentile(null, 97.5)), 4),
                              "p_two_sided": round(float(max(d.mean(), 1.0 / (perm_n + 1))), 4),
                              "perm_reproducible": round(float(np.abs(null - 0.5).std()), 4),
                              "secs": round(time.time() - t0, 1)})
                logger.info(f"  [{tname}/{cond}/{fname}] C-grid "
                            f"{[r['AUC'] for r in rows if r.get('family') == fname and r.get('axis') == 'C'][-len(C_GRID):]} "
                            f"perm p={prows[-1]['p_two_sided']}")

    pd.DataFrame(rows).to_csv(OUT / "stab_Cgrid.csv", index=False)
    pd.DataFrame(prows).to_csv(OUT / "stab_perm.csv", index=False)
    logger.info("\n" + pd.DataFrame(prows).to_string(index=False))


# ---------------------------------------------------------------- (2) win -------
def load_win_counts():
    return pd.read_csv(QC_DIR / "window_counts.tsv", sep="\t").set_index("participant_id")


def part_win(smoke=0):
    tasks_map, sp_r, sp_w, _ = tasks(smoke)
    wc = load_win_counts()
    fams = {"Spectral120": slice(None), "Spectral30": rel30()}

    rows, subj_rows = [], []
    for tname, (subs, y) in tasks_map.items():
        idx = [i for i, s in enumerate(subs) if s in wc.index]
        subs_ok = [subs[i] for i in idx]
        y_ok = y[idx]
        n_r = np.array([wc.loc[s, "n_rest_windows"] for s in subs_ok], float)
        n_w = np.array([wc.loc[s, "n_walk_windows"] for s in subs_ok], float)
        d = n_w - n_r
        rt = n_r / np.maximum(n_w, 1)

        # Per participant: window count + out-of-fold score in both conditions (for checking and plotting)
        sco = {}
        for fname, tag in fams.items():
            for cond, sp in (("rest", sp_r), ("walk", sp_w)):
                sco[(fname, cond)] = loso_score(np.array([sp[s] for s in subs_ok])[:, tag], y_ok)
        for i, s in enumerate(subs_ok):
            subj_rows.append({"task": tname, "participant_id": s, "y": y_ok[i],
                              "n_rest": n_r[i], "n_walk": n_w[i], "diff": d[i],
                              **{f"{f}_{c}": round(sco[(f, c)][i], 4) for (f, c) in sco}})

        masks = {
            "all": np.ones(len(subs_ok), bool),
            "matched_le5": np.abs(d) <= 5,
            "matched_le10": np.abs(d) <= 10,
            "walk_ge30": n_w >= 30,
            "both_ge40": (n_r >= 40) & (n_w >= 40),
            "ratio_0.8_1.25": (rt >= 0.8) & (rt <= 1.25),
        }
        for fname, tag in fams.items():
            Xall_r = np.array([sp_r[s] for s in subs_ok])[:, tag]
            Xall_w = np.array([sp_w[s] for s in subs_ok])[:, tag]
            for mname, m in masks.items():
                if m.sum() < 20 or len(np.unique(y_ok[m])) < 2:
                    rows.append({"task": tname, "family": fname, "subset": mname,
                                 "n": int(m.sum()), "note": "skipped (too small / single class)"})
                    continue
                a_r = auc(loso_score(Xall_r[m], y_ok[m]), y_ok[m])
                a_w = auc(loso_score(Xall_w[m], y_ok[m]), y_ok[m])
                sr = loso_score(Xall_r[m], y_ok[m])
                sw = loso_score(Xall_w[m], y_ok[m])
                dd, lo, hi = r2.boot_delta_auc(sw, sr, y_ok[m], b=B)
                _, p, _ = r2.delong(sw, sr, y_ok[m])
                rows.append({"task": tname, "family": fname, "subset": mname,
                             "n": int(m.sum()), "n_pos": int(y_ok[m].sum()),
                             "AUC_rest": round(a_r, 4), "AUC_walk": round(a_w, 4),
                             "dAUC_walk_minus_rest": round(dd, 4),
                             "CI95": f"[{lo:.3f},{hi:.3f}]", "DeLong_p": round(float(p), 4),
                             "median_n_rest": float(np.median(n_r[m])),
                             "median_n_walk": float(np.median(n_w[m]))})
            # Spearman correlation of score and window count (do more windows give higher scores?)
            for cond, key in (("rest", f"{fname}_rest"), ("walk", f"{fname}_walk")):
                rho, pv = spearmanr(n_r if cond == "rest" else n_w, sco[(fname, cond)])
                rows.append({"task": tname, "family": fname, "subset": f"spearman_{cond}_windows",
                             "n": len(subs_ok), "note": f"rho={rho:.3f} p={pv:.4f}"})

    pd.DataFrame(subj_rows).to_csv(OUT / "win_subject.tsv", sep="\t", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "win_subset.csv", index=False)
    logger.info("\n" + df[df["subset"].str.startswith(("matched", "all", "walk", "both", "ratio"))]
                .to_string(index=False))


# ---------------------------------------------------------------- (3) ladder ----
def _wfeat_one(args):
    """Worker process: compute the 120 window-level features of one participant and condition and cache them.

    The window-level features reuse the extraction functions of features.py (not rewritten), because the three tiers of the ladder
    must rest on exactly the same feature definition; otherwise the tiers are not comparable.
    """
    sub, cond, rebuild = args
    cache = WF / f"{sub}_{cond}.npz"
    if cache.exists() and not rebuild:
        return (sub, cond, "cached", 0)
    chs = pd.read_csv(CLEAN_DATA_DIR / "target_montage.tsv", sep="\t")["channel"].tolist()
    c = d02.load_participant_cache(sub, chs)
    if c is None:
        return (sub, cond, "missing", 0)
    wins = d02.to_microvolt(c[cond])
    sf = d02.PREPROCESS["sf_target"]
    rows = []
    for w in range(wins.shape[0]):
        data = wins[w]
        ch_f = np.concatenate([
            d02.extract_spectral_features(data, sf),
            d02.extract_aperiodic_features(data, sf),
            d02.extract_time_features(data),
            d02.extract_complexity_features(data)], axis=1)
        rows.append(d02.extract_spatial_summary(ch_f, chs))
    np.savez_compressed(str(cache), W=np.asarray(rows, dtype=np.float32))
    return (sub, cond, "built", len(rows))


def ensure_wfeat(pairs, rebuild=False, jobs=1):
    """Prepare all required window-level feature caches first (multi-processing allowed; no KMeans involved, so thread pinning and reproducibility are unaffected)."""
    todo = [(s, c, rebuild) for (s, c) in pairs]
    if jobs <= 1:
        return [_wfeat_one(t) for t in todo]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(_wfeat_one, todo, chunksize=1))


def load_wfeat(sub, cond, subj, tol=1e-4):
    """Read the caches and self-check: the mean over windows must equal the stored participant-level feature row."""
    cache = WF / f"{sub}_{cond}.npz"
    if not cache.exists():
        return None
    W = np.load(str(cache))["W"].astype(float)
    m = W.mean(axis=0)
    if not np.allclose(m, subj, rtol=tol, atol=1e-8):
        bad = int(np.argmax(np.abs(m - subj) / (np.abs(subj) + 1e-12)))
        logger.warning(f"  window-level mean != participant-level feature for {sub}/{cond}, columns {bad} "
                       f"{m[bad]:.6g} vs {subj[bad]:.6g}")
    return W


def _fit_fold(Xtr, ytr, Xte):
    sc = RobustScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l2", C=1.0, class_weight="balanced",
                             max_iter=5000, random_state=SEED)
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def part_ladder(rebuild, smoke=0, jobs=1):
    """Three tiers, window-level (leaky) / participant-level 5-fold / LOSO: same features, same classifier, only the unit of splitting differs."""
    tasks_map, sp_r, sp_w, _cols = tasks(smoke)
    fams = {"Spectral120": slice(None), "Spectral30": rel30()}

    pairs = sorted({(s, c) for subs, _ in tasks_map.values()
                    for s in subs for c in ("rest", "walk")})
    logger.info(f"  window-level features needed for {len(pairs)} (participant, condition) pairs, jobs={jobs}")
    t0 = time.time()
    res = ensure_wfeat(pairs, rebuild, jobs)
    built = sum(1 for r in res if r[2] == "built")
    miss = [r[:2] for r in res if r[2] == "missing"]
    logger.info(f"  window-level features ready: {built} built, {len(res) - built - len(miss)} cached, "
                f"{len(miss)} missing {miss[:5]}, {time.time() - t0:.0f}s")

    rows = []
    for tname, (subs, y) in tasks_map.items():
        if len(np.unique(y)) < 2:
            logger.warning(f"  [{tname}] only one class in the labels, skipped")
            continue
        ymap = dict(zip(subs, y))
        for cond, sp in (("rest", sp_r), ("walk", sp_w)):
            per_sub = {}
            for s in subs:
                W = load_wfeat(s, cond, sp[s])
                if W is not None:
                    per_sub[s] = W
            if len(per_sub) < 10:
                logger.warning(f"  [{tname}/{cond}] {len(per_sub)} usable participants, skipped")
                continue
            names = list(per_sub)
            sub_y = np.array([ymap[s] for s in names])
            for fname, tag in fams.items():
                # ---- Tier W: windows treated as independent samples in a random five-fold split (windows of one participant appear on both sides) ----
                Xw = np.vstack([per_sub[s][:, tag] for s in names])
                yw = np.concatenate([np.full(len(per_sub[s]), ymap[s]) for s in names])
                owner = np.concatenate([np.full(len(per_sub[s]), i) for i, s in enumerate(names)])
                oof = np.full(len(yw), np.nan)
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xw, yw):
                    oof[te] = _fit_fold(Xw[tr], yw[tr], Xw[te])
                sub_mean = np.array([np.nanmean(oof[owner == i]) for i in range(len(names))])
                rows.append({"task": tname, "condition": cond, "family": fname,
                             "tier": "W_window_split(leaky)", "n_unit": len(yw),
                             "n_subjects": len(names), "AUC": round(auc(oof, yw), 4),
                             "AUC_subject_averaged": round(auc(sub_mean, sub_y), 4)})

                # ---- Tiers S5 / LOSO: participant-level features ----
                Xs = np.array([sp[s] for s in names])[:, tag]
                oof5 = np.full(len(sub_y), np.nan)
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xs, sub_y):
                    oof5[te] = _fit_fold(Xs[tr], sub_y[tr], Xs[te])
                rows.append({"task": tname, "condition": cond, "family": fname,
                             "tier": "S5_subject_5fold", "n_unit": len(sub_y),
                             "n_subjects": len(sub_y), "AUC": round(auc(oof5, sub_y), 4),
                             "AUC_subject_averaged": ""})
                rows.append({"task": tname, "condition": cond, "family": fname,
                             "tier": "LOSO(main)", "n_unit": len(sub_y),
                             "n_subjects": len(sub_y),
                             "AUC": round(auc(loso_score(Xs, sub_y), sub_y), 4),
                             "AUC_subject_averaged": ""})
                logger.info(f"  [{tname}/{cond}/{fname}] three-tier ladder done (n_sub={len(names)})")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ladder.csv", index=False)
    logger.info("\n" + df.to_string(index=False))


# ------------------------------------------------------------- (4) equalize ----
def part_equalize(smoke=0, draws=20):
    """(4) Window-count equalisation: no participant is dropped; the window counts of both conditions are subsampled to a common k and the participant-level features are recomputed.

    Dropping participants in (2) (|n_walk - n_rest| <= 5) removes the 15 participants with extreme window counts, whose out-of-fold
    scores are extreme values such as 0.0000 / 0.9994, i.e. the condition effect could be produced by a few unstable
    feature vectors. Dropping is not a good way to answer this question (it removes signal and noise together),
    so the difference in averaging depth is removed directly instead: k windows are drawn at random per participant and condition and averaged,
    and this is repeated many times to obtain the distribution of the condition difference. k <= min(n_rest, n_walk) is the fair choice.
    """
    tasks_map, sp_r, sp_w, _cols = tasks(smoke)
    fams = {"Spectral120": slice(None), "Spectral30": rel30()}
    rows = []
    for tname, (subs, y) in tasks_map.items():
        if len(np.unique(y)) < 2:
            continue
        ymap = dict(zip(subs, y))
        Wr = {s: load_wfeat(s, "rest", sp_r[s]) for s in subs}
        Ww = {s: load_wfeat(s, "walk", sp_w[s]) for s in subs}
        avail = [s for s in subs if Wr[s] is not None and Ww[s] is not None]
        nmin = np.array([min(len(Wr[s]), len(Ww[s])) for s in avail])
        for k in (10, 20, 40, 80):
            keep = nmin >= k
            if keep.sum() < 20:
                rows.append({"task": tname, "k": k, "n": int(keep.sum()),
                             "note": "skipped (too few subjects with >=k windows)"})
                continue
            names = [s for s, ok in zip(avail, keep) if ok]
            sub_y = np.array([ymap[s] for s in names])
            for fname, tag in fams.items():
                a_r, a_w, dd = [], [], []
                for d in range(draws):
                    rg = np.random.default_rng(SEED + d)
                    Xr = np.array([Wr[s][rg.choice(len(Wr[s]), k, replace=False)][:, tag].mean(0)
                                   for s in names])
                    Xw = np.array([Ww[s][rg.choice(len(Ww[s]), k, replace=False)][:, tag].mean(0)
                                   for s in names])
                    sr, sw = loso_score(Xr, sub_y), loso_score(Xw, sub_y)
                    ar, aw = auc(sr, sub_y), auc(sw, sub_y)
                    a_r.append(ar)
                    a_w.append(aw)
                    dd.append(aw - ar)
                a_r, a_w, dd = np.array(a_r), np.array(a_w), np.array(dd)
                rows.append({"task": tname, "k": k, "n": len(names),
                             "n_pos": int(sub_y.sum()), "family": fname,
                             "draws": draws,
                             "AUC_rest_mean": round(float(a_r.mean()), 4),
                             "AUC_rest_range": f"[{np.percentile(a_r, 2.5):.3f},{np.percentile(a_r, 97.5):.3f}]",
                             "AUC_walk_mean": round(float(a_w.mean()), 4),
                             "AUC_walk_range": f"[{np.percentile(a_w, 2.5):.3f},{np.percentile(a_w, 97.5):.3f}]",
                             "dAUC_mean": round(float(dd.mean()), 4),
                             "dAUC_range": f"[{np.percentile(dd, 2.5):.3f},{np.percentile(dd, 97.5):.3f}]",
                             "frac_draws_walk_better": round(float((dd > 0).mean()), 2),
                             "note": ""})
                logger.info(f"  [{tname}/k={k}/{fname}] rest={a_r.mean():.3f} "
                            f"walk={a_w.mean():.3f} d={dd.mean():+.3f} "
                            f"(walk better in {(dd > 0).mean() * 100:.0f}% draws, n={len(names)})")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "equalize.csv", index=False)
    logger.info("\n" + df.to_string(index=False))


# ---------------------------------------------------------------- main --------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="stab,win,ladder,eq")
    ap.add_argument("--perm", type=int, default=200)
    ap.add_argument("--rebuild-wfeat", action="store_true")
    ap.add_argument("--smoke", type=int, default=0,
                    help="use only the first N participants (smoke test, not for the reported numbers)")
    ap.add_argument("--jobs", type=int, default=0,
                    help="number of processes for window-level feature extraction (0 = half the CPU count)")
    a = ap.parse_args()
    parts = [x.strip() for x in a.part.split(",")]
    if a.smoke:
        # smoke-test output is stored separately and never overwrites the reported numbers
        globals()["OUT"] = OUT / f"smoke_n{a.smoke}"
        OUT.mkdir(parents=True, exist_ok=True)
    jobs = a.jobs or max(1, (os.cpu_count() or 2) // 2)
    logger.info("=" * 66)
    logger.info(f"robustness parts={parts} permutations={a.perm} smoke={a.smoke} jobs={jobs} "
                f"threads pinned={os.environ.get('OMP_NUM_THREADS') == '1'}")
    if "stab" in parts:
        part_stab(a.perm, a.smoke)
    if "win" in parts:
        part_win(a.smoke)
    if "ladder" in parts:
        part_ladder(a.rebuild_wfeat, a.smoke, jobs)
    if "eq" in parts:
        part_equalize(a.smoke)
    logger.info(f"Output written to: {OUT}")


if __name__ == "__main__":
    main()
