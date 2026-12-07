"""
reliability.py - Split-half reliability of the classifier scores and the noise-corrected ceiling (LOSO)

Why this step:
    A macro-BA of about 0.70 has two readings: the effect is of this size, or a larger effect is attenuated by
    measurement noise. Split-half reliability separates the two and bounds what longer recordings could achieve.

Method:
    * Windows are split by odd/even index, not into first and second halves; a first/second split mixes in slow
      drift and falling alertness and underestimates reliability
    * The quantity of interest is the reliability of the classifier score, not of the features (absolute-power
      features carry a participant-level gain factor that replicates perfectly between halves)
    * Scores are out-of-fold: a held-out participant never enters its own training set
    * Both halves are scored under the leave-one-subject-out (LOSO) partition of the main analysis, with the same
      feature family (S120) and the same classifier. LOSO has no random split, so there is no second seeded
      assignment; as a conservative bound the second half is also scored under an independently seeded
      five-fold partition ("cross-partition"), and the smaller of the two correlations is used
    * Spearman-Brown extrapolation:  rho_full = 2r / (1 + r);  rho(kT) = k * rho / (1 + (k - 1) * rho)
      noise-corrected ceiling:        BA_ceiling = Phi( Phi^-1(BA_obs) / sqrt(rho) )      [binary classification only]

Usage:
    python reliability.py --view walk
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from config import CLEAN_DATA_DIR, RESULT_DIR, PREPROCESS, setup_logger
import features as feat
from loso_lib import fit_predict_lr

logger = setup_logger("reliability")
CROSS_SEED = 7


def cohort(task):
    lab = pd.read_csv(str(CLEAN_DATA_DIR / "subtype_labels.tsv"), sep="\t")
    m = {"PIGD": 0, "TD": 1} if task == "pigd_td" else {"HC": 0, "PIGD": 1, "TD": 2}
    lab = lab[lab["subtype"].isin(m)].copy()
    lab["y"] = lab["subtype"].map(m).astype(int)
    return dict(zip(lab["participant_id"], lab["y"]))


# ============================================================
# 1. Odd/even split-half features
# ============================================================
def build_half_features(subs, target_chs, view):
    """Take the odd- and even-indexed windows of each participant and extract the S120 features from each half."""
    sf = PREPROCESS["sf_target"]
    fa, fb, used = {}, {}, []
    t0 = time.time()
    for i, s in enumerate(subs):
        cache = feat.load_participant_cache(s, target_chs)
        if cache is None:
            continue
        w = feat.to_microvolt(cache[view])          # (n_win, n_ch, n_samp), uV
        if w.shape[0] < 8:
            continue
        fa[s] = feat.extract_all_features(w[0::2], target_chs, sf)
        fb[s] = feat.extract_all_features(w[1::2], target_chs, sf)
        used.append(s)
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            logger.info(f"  Split-half features {i + 1}/{len(subs)}  "
                        f"({el:.0f}s, about {el / (i + 1) * (len(subs) - i - 1):.0f}s remaining)")
    return pd.DataFrame(fa).T, pd.DataFrame(fb).T, used


# ============================================================
# 2. Out-of-fold decision scores
# ============================================================
def loso_scores(X, labels_map):
    """Out-of-fold P(TD) under LOSO: {participant: score}."""
    subs = list(X.index)
    out = {}
    for s in subs:
        tr = [t for t in subs if t != s]
        out[s] = fit_predict_lr(X.loc[tr].values.astype(float), X.loc[[s]].values.astype(float),
                               [labels_map[t] for t in tr])
    return out


def fivefold_scores(X, labels_map, seed):
    """Out-of-fold P(TD) under a stratified five-fold partition with an independent seed."""
    subs = np.array(list(X.index))
    y = np.array([labels_map[s] for s in subs])
    k = max(2, min(5, int(min(np.bincount(y)))))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    out = {}
    for tr, te in skf.split(subs, y):
        tr_l, te_l = list(subs[tr]), list(subs[te])
        A = X.loc[tr_l].values.astype(float)
        from sklearn.preprocessing import RobustScaler
        from sklearn.linear_model import LogisticRegression
        scaler = RobustScaler().fit(A)
        clf = LogisticRegression(penalty="l2", C=1.0, class_weight="balanced", max_iter=5000, random_state=seed)
        clf.fit(scaler.transform(A), [labels_map[t] for t in tr_l])
        pr = clf.predict_proba(scaler.transform(X.loc[te_l].values.astype(float)))
        j = list(clf.classes_).index(1)
        for t, p in zip(te_l, pr):
            out[t] = float(p[j])
    return out


def pearson(a, b):
    A = np.asarray(a, float) - np.mean(a)
    B = np.asarray(b, float) - np.mean(b)
    den = float(np.sqrt((A ** 2).sum() * (B ** 2).sum()))
    return float((A * B).sum()) / den if den > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pigd_td")
    ap.add_argument("--view", default="walk", choices=["rest", "walk"])
    args = ap.parse_args()

    labels_map = cohort(args.task)
    target_chs = pd.read_csv(str(CLEAN_DATA_DIR / "target_montage.tsv"), sep="\t")["channel"].tolist()

    logger.info("=" * 60)
    logger.info(f"reliability (LOSO)  task={args.task}  view={args.view}")
    logger.info("=" * 60)

    # --- 0. Observed out-of-fold performance of the same pipeline on the full recording ---
    full = pd.read_csv(str(CLEAN_DATA_DIR / "features" / f"features_{args.view}.tsv"), sep="\t") \
        .set_index("participant_id")
    full = full.loc[[s for s in full.index if s in labels_map]]
    s_full = loso_scores(full, labels_map)
    common_all = sorted(s_full)
    yv = np.array([labels_map[s] for s in common_all])
    pv = np.array([s_full[s] for s in common_all])
    pred = (pv >= 0.5).astype(int)
    ba_obs = float(np.mean([(pred[yv == c] == c).mean() for c in (0, 1)]))
    auc_obs = float(roc_auc_score(yv, pv))
    logger.info(f"\n--- 0. Observed LOSO performance (full recording, n={len(common_all)}) ---")
    logger.info(f"  BA_obs = {ba_obs:.4f}   AUC = {auc_obs:.4f}")

    # --- 1. Odd/even split-half feature extraction ---
    logger.info("\n--- 1. Odd/even split-half feature extraction (the slowest step) ---")
    FA, FB, used = build_half_features(list(labels_map), target_chs, args.view)
    logger.info(f"  Done for {len(used)} participants, feature dimension {FA.shape[1]}")

    # --- 2. Out-of-fold decision scores ---
    logger.info("\n--- 2. Out-of-fold decision scores ---")
    sA = loso_scores(FA, labels_map)
    sB = loso_scores(FB, labels_map)
    sB_cross = fivefold_scores(FB, labels_map, CROSS_SEED)

    common = sorted(set(sA) & set(sB))
    a = np.array([sA[s] for s in common])
    b = np.array([sB[s] for s in common])
    r_same = pearson(a, b)
    common_c = sorted(set(sA) & set(sB_cross))
    r_cross = pearson(np.array([sA[s] for s in common_c]), np.array([sB_cross[s] for s in common_c]))
    logger.info(f"  Same LOSO partition: r_half = {r_same:.4f}  (n={len(common)})")
    logger.info(f"  Cross-partition:     r_half = {r_cross:.4f}  (n={len(common_c)})")
    r_use = min(r_same, r_cross)          # conservative choice
    logger.info(f"  -> conservative value used: r_half = {r_use:.4f}")

    rho = 2 * r_use / (1 + r_use)
    logger.info(f"  Spearman-Brown extrapolation to the full recording: rho = {rho:.4f}")

    # --- 3. Noise-corrected ceiling ---
    logger.info("\n--- 3. Noise-corrected ceiling ---")
    z = norm.ppf(ba_obs)
    rows = []
    for k in [1, 2, 4, 8]:
        rk = k * rho / (1 + (k - 1) * rho)
        ceil = float(norm.cdf(z / np.sqrt(rk)))
        rows.append({"factor": f"{k}x", "rho": rk, "BA_ceiling": ceil})
        logger.info(f"  Recording length {k:>1}x : rho={rk:.4f}  BA_ceiling={ceil:.4f}")
    c1 = rows[0]["BA_ceiling"]
    logger.info(f"\n  Ceiling BA <= {c1:.4f}; observed BA = {ba_obs:.4f}; distance = {c1 - ba_obs:+.4f}")

    # --- 4. Output ---
    out_dir = RESULT_DIR / "subtype" / f"{args.task}_reliability_{args.view}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"metric": "r_half_same_partition", "value": r_same},
                  {"metric": "r_half_cross_partition", "value": r_cross},
                  {"metric": "r_half_used_conservative", "value": r_use},
                  {"metric": "rho_full_spearman_brown", "value": rho},
                  {"metric": "BA_obs", "value": ba_obs},
                  {"metric": "AUC_obs", "value": auc_obs},
                  {"metric": "BA_ceiling", "value": c1}]) \
        .to_csv(str(out_dir / "reliability.csv"), index=False)
    pd.DataFrame(rows).to_csv(str(out_dir / "ceiling_by_length.csv"), index=False)
    pd.DataFrame({"participant_id": common, "score_A": a, "score_B": b}) \
        .to_csv(str(out_dir / "split_half_scores.csv"), index=False)
    logger.info(f"\nResults saved to {out_dir}")
    print(f"\nr_half(LOSO)={r_same:.4f}  r_half(cross)={r_cross:.4f}  rho={rho:.4f}  "
          f"BA_obs={ba_obs:.4f}  AUC={auc_obs:.4f}  BA_ceiling={c1:.4f}")


if __name__ == "__main__":
    main()
