"""
reliability.py - Split-half reliability of the classifier scores and the noise-corrected ceiling

Why this step:
    After observing a macro-BA of 0.72 there are two mutually exclusive interpretations:
        (a) the effect is genuinely of this size (a true moderate effect)
        (b) the true effect is larger but attenuated by measurement noise (unreliable measurement)
    Split-half reliability separates the two and gives an upper bound on what longer recordings could achieve.

Method (step 13.2 of the leakage audit):
    * Windows are split by **odd/even index**, not into first and second halves; a first/second split mixes in slow drift and
      falling alertness and underestimates reliability
      * The quantity of interest is the reliability of the **classifier score**, not of the features
      (absolute-power features contain a participant-level gain factor and replicate perfectly between halves, which inflates reliability without carrying discriminative information)
    * The scores must be **out-of-fold** (a sample is never in its own training fold); in-sample reliability is really an overfitting detector
    * Halves A and B share the same fold assignment; a "cross-seed" variant is also reported as a conservative lower bound
    * Spearman-Brown extrapolation:  rho_full = 2r / (1 + r);  rho(kT) = k * rho / (1 + (k - 1) * rho);  noise-corrected ceiling:  BA_ceiling = Phi( Phi^-1(BA_obs) / sqrt(rho) )      [binary classification only]

Usage:
    python reliability.py --task pigd_td --view walk --limit 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent))
from config import CLEAN_DATA_DIR, CACHE_DIR, RESULT_DIR, PREPROCESS, setup_logger

import importlib.util as _ilu
_p = Path(__file__).parent / "features.py"
_sp = _ilu.spec_from_file_location("m02", str(_p))
m02 = _ilu.module_from_spec(_sp)
_sp.loader.exec_module(m02)

logger = setup_logger("reliability")

BA_OBS = 0.7236      # pooled out-of-fold macro-BA of ExtraTrees + walk features (from the earlier five-fold runs)


def cohort(task):
    lab = pd.read_csv(str(CLEAN_DATA_DIR / "subtype_labels.tsv"), sep="\t")
    if task == "pigd_td":
        m = {"PIGD": 0, "TD": 1}
        lab = lab[lab["subtype"].isin(m)].copy()
        lab["y"] = lab["subtype"].map(m).astype(int)
    else:
        m = {"HC": 0, "PIGD": 1, "TD": 2}
        lab = lab[lab["subtype"].isin(m)].copy()
        lab["y"] = lab["subtype"].map(m).astype(int)
    return dict(zip(lab["participant_id"], lab["y"]))


def folds_of(task):
    d = CLEAN_DATA_DIR / "cv_splits_subtype" / task
    out = []
    for k in range(5):
        def _l(n):
            return pd.read_csv(str(d / f"fold_{k}_{n}.tsv"), sep="\t")["participant_id"].tolist()
        out.append((_l("train"), _l("val"), _l("test")))
    return out


def own_folds(subs, y, seed):
    n_min = int(min(np.bincount(y)))
    k = max(2, min(5, n_min))          # reduce the number of folds automatically for small samples to avoid a ValueError
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(list(np.array(subs)[tr]), [], list(np.array(subs)[te]))
            for tr, te in skf.split(subs, y)]


# ============================================================
# 1. Odd/even split-half features
# ============================================================
def build_half_features(subs, target_chs, view, limit=0):
    """For each participant, take the odd- and even-indexed walk (or rest) windows and extract features from each half."""
    sf = PREPROCESS["sf_target"]
    fa, fb, used = {}, {}, []
    t0 = time.time()
    for i, s in enumerate(subs):
        cache = m02.load_participant_cache(s, target_chs)
        if cache is None:
            continue
        w = m02.to_microvolt(cache[view])          # (n_win, n_ch, n_samp), µV
        if w.shape[0] < 8:
            continue
        A, B = w[0::2], w[1::2]                    # odd / even windows
        fa[s] = m02.extract_all_features(A, target_chs, sf)
        fb[s] = m02.extract_all_features(B, target_chs, sf)
        used.append(s)
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            logger.info(f"  Split-half features {i+1}/{len(subs)}  "
                        f"({el:.0f}s, about {el/(i+1)*(len(subs)-i-1):.0f}s remaining)")
        if limit and len(used) >= limit:
            break
    return pd.DataFrame(fa).T, pd.DataFrame(fb).T, used


# ============================================================
# 2. Out-of-fold decision scores
# ============================================================
def oof_scores(X, labels_map, fold_list):
    """Return the out-of-fold scores as {sub_id: P(TD)}."""
    sub_index = set(X.index)
    out = {}
    for tr, va, te in fold_list:
        tr = [s for s in tr if s in sub_index]
        te = [s for s in te if s in sub_index]
        if not tr or not te:
            continue
        A = X.loc[tr].values.astype(float)
        B = X.loc[te].values.astype(float)
        sc = RobustScaler().fit(A)
        m = ExtraTreesClassifier(n_estimators=500, random_state=42,
                                 class_weight="balanced", n_jobs=-1)
        m.fit(sc.transform(A), [labels_map[s] for s in tr])
        pr = m.predict_proba(sc.transform(B))
        cls = list(m.classes_)
        j1 = cls.index(1) if 1 in cls else len(cls) - 1
        for k, s in enumerate(te):
            out[s] = float(pr[k, j1])
    return out


def pearson(a, b):
    A = np.asarray(a, float) - np.mean(a)
    B = np.asarray(b, float) - np.mean(b)
    num = float((A * B).sum())
    den = float(np.sqrt((A ** 2).sum() * (B ** 2).sum()))
    return num / den if den > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pigd_td")
    ap.add_argument("--view", default="walk", choices=["rest", "walk"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    labels_map = cohort(args.task)
    subs = list(labels_map.keys())
    if args.limit:
        subs = subs[:args.limit]
    target_chs = pd.read_csv(str(CLEAN_DATA_DIR / "target_montage.tsv"),
                             sep="\t")["channel"].tolist()

    logger.info("=" * 60)
    logger.info(f"reliability  task={args.task}  view={args.view}  n={len(subs)}")
    logger.info("=" * 60)

    logger.info("\n--- 1. Odd/even split-half feature extraction (the slowest step) ---")
    FA, FB, used = build_half_features(subs, target_chs, args.view, args.limit)
    logger.info(f"  Done for {len(used)} participants, feature dimension {FA.shape[1]}")

    sub_list = [s for s in used if s in labels_map]
    y = np.array([labels_map[s] for s in sub_list])
    f_same = folds_of(args.task)
    f_same = [(tr, va, [s for s in te if s in sub_list]) for tr, va, te in f_same]
    f_cross = own_folds(sub_list, y, seed=7)

    logger.info("\n--- 2. Out-of-fold decision scores ---")
    sA = oof_scores(FA, labels_map, f_same)
    sB_same = oof_scores(FB, labels_map, f_same)
    sB_cross = oof_scores(FB, labels_map, f_cross)

    common = sorted(set(sA) & set(sB_same))
    a = np.array([sA[s] for s in common])
    b = np.array([sB_same[s] for s in common])
    r_same = pearson(a, b)
    common_c = sorted(set(sA) & set(sB_cross))
    b2 = np.array([sB_cross[s] for s in common_c])
    r_cross = pearson(np.array([sA[s] for s in common_c]), b2)

    logger.info(f"  Same fold assignment: r_half = {r_same:.4f}  (n={len(common)})")
    logger.info(f"  Cross-seed: r_half = {r_cross:.4f}  (n={len(common_c)})")
    r_use = min(r_same, r_cross)          # conservative choice
    logger.info(f"  -> conservative value used: r_half = {r_use:.4f}")

    rho = 2 * r_use / (1 + r_use)
    logger.info(f"  Spearman-Brown extrapolation to the full recording: rho = {rho:.4f}")

    logger.info("\n--- 3. Noise-corrected ceiling ---")
    logger.info(f"  Observed BA_obs = {BA_OBS:.4f}   (the formula holds for binary classification only)")
    z = norm.ppf(BA_OBS)
    rows = []
    for k in [1, 2, 4, 8]:
        rk = k * rho / (1 + (k - 1) * rho)
        ceil = norm.cdf(z / np.sqrt(rk))
        rows.append({"factor": f"{k}x", "rho": rk, "BA_ceiling": ceil})
        logger.info(f"  Recording length {k:>1}x : rho={rk:.4f}  BA_ceiling={ceil:.4f}")

    # Interpretation
    c1 = rows[0]["BA_ceiling"]
    logger.info("\n--- 4. Interpretation ---")
    if rho >= 0.9:
        qual = "excellent"
    elif rho >= 0.75:
        qual = "good"
    elif rho >= 0.6:
        qual = "fair"
    else:
        qual = "poor"
    logger.info(f"  Score reliability rho = {rho:.4f} ({qual})")
    logger.info(f"  Ceiling BA <= {c1:.4f} (cannot be exceeded even with recordings of unlimited length)")
    logger.info(f"  Observed BA = {BA_OBS:.4f}  ->  distance to the ceiling = {c1 - BA_OBS:+.4f}")
    if c1 - BA_OBS < 0.02:
        logger.info("  => The ceiling is close to the observed value: measurement noise is not the limiting factor, "
                    "the effect is of this size (a true moderate effect)")
    else:
           logger.info("  => The ceiling is clearly above the observed value: longer or less noisy recordings could still help")

    out_dir = RESULT_DIR / "subtype" / f"{args.task}_reliability_{args.view}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"metric": "r_half_same_folds", "value": r_same},
                  {"metric": "r_half_cross_seed", "value": r_cross},
                  {"metric": "r_half_used (conservative)", "value": r_use},
                  {"metric": "rho_full (Spearman-Brown)", "value": rho},
                  {"metric": "BA_obs", "value": BA_OBS},
                  {"metric": "BA_ceiling", "value": c1}]) \
      .to_csv(str(out_dir / "reliability.csv"), index=False)
    pd.DataFrame(rows).to_csv(str(out_dir / "ceiling_by_length.csv"), index=False)
    pd.DataFrame({"participant_id": common, "score_A": a, "score_B": b}) \
      .to_csv(str(out_dir / "split_half_scores.csv"), index=False)

    L = [f"# {args.task} / {args.view} - split-half reliability and noise-corrected ceiling", "",
         "| Quantity | Value |", "|---|---|",
         f"| r_half (same fold assignment) | {r_same:.4f} |",
         f"| r_half (cross-seed, conservative) | {r_cross:.4f} |",
         f"| r_half (used) | {r_use:.4f} |",
         f"| rho_full (Spearman-Brown extrapolation to the full recording) | {rho:.4f} |",
         f"| BA_obs | {BA_OBS:.4f} |",
         f"| BA_ceiling | {c1:.4f} |", "",
         "## Extrapolation to longer recordings", "", "| Recording length | rho | BA_ceiling |", "|---|---|---|"]
    for r in rows:
        L.append(f"| {r['factor']} | {r['rho']:.4f} | {r['BA_ceiling']:.4f} |")
    L += ["", f"Score reliability rho={rho:.4f} ({qual}).",
          f"Ceiling BA <= {c1:.4f}, observed BA = {BA_OBS:.4f}, distance {c1-BA_OBS:+.4f}.", "",
          "BA_ceiling = Phi(Phi^-1(BA_obs)/sqrt(rho)) holds for binary classification only (anchor 0.5)."]
    (out_dir / "summary.md").write_text("\n".join(L), encoding="utf-8")
    logger.info(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
