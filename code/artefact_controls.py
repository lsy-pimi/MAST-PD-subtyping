"""
artefact_controls.py - Answers three questions

  #1 Decisive control: is the subtype signal in the walking-state EEG **a muscle artefact**?
      (a) Band restriction: drop gamma (30-40 Hz) / keep only delta, theta, alpha (<= 13 Hz)
      (b) Regional decomposition: drop frontal + temporal regions (EMG sources) / run each region alone
      (c) Relative power vs absolute power
      * Pre-declared criterion: low frequencies survive + signal in non-artefact regions + relative power survives => usable as the main task;
        any failure means the signal is carried by artefacts or broadband amplitude.

  #2 Cross-condition transfer: is the walking signal **shared** with rest or **condition-specific**?
      Pre-declared criterion, based on the 95% CI of the cross-condition AUC:
        lower bound > 0.50  => the two conditions share the discriminative signal
        upper bound < 0.55  => condition-specific (the fusion gain only reflects more data)
        otherwise           => inconclusive

  #3 Subsample stability: does the effect depend on a few participants?
      Draw 75% of the participants at random 200 times and look at the distribution of the out-of-fold macro-AUC

Feature layout (120 features, from features.extract_all_features):
    6 spatial blocks x 20 features, block order = [global, frontal, central, parietal, temporal, occipital]
    within a block, 20 features = [abs delta/theta/alpha/beta/gamma (0-4), rel delta/theta/alpha/beta/gamma (5-9), theta/beta (10), alpha/beta (11),
                  aperiodic 2 (12-13), time-domain 4 (14-17), complexity 2 (18-19)]

Usage:
    python artefact_controls.py --task pigd_td
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from config import CLEAN_DATA_DIR, FEATURES_DIR, RESULT_DIR, setup_logger

logger = setup_logger("artefact_controls")

REGIONS = ["global", "frontal", "central", "parietal", "temporal", "occipital"]
N_BLK, N_FEAT = 6, 20


# ---------- Feature-index utilities ----------
def by_feature(j_list):
    """Take the j-th feature type within all spatial blocks."""
    return [r * N_FEAT + j for r in range(N_BLK) for j in j_list]


def by_region(r_list):
    return [r * N_FEAT + j for r in r_list for j in range(N_FEAT)]


def drop_feature(j_list):
    return [i for i in range(N_BLK * N_FEAT) if (i % N_FEAT) not in j_list]


def drop_region(r_list):
    return [i for i in range(N_BLK * N_FEAT) if (i // N_FEAT) not in r_list]


FEATSETS = {
    "All features (baseline)":            list(range(120)),
    "Drop gamma (30-40 Hz)":        drop_feature([4, 9]),
    "Low frequencies only (<= 13 Hz)":      by_feature([0, 1, 2, 5, 6, 7]),
    "Drop frontal + temporal (EMG sources)":       drop_region([1, 4]),
    "Relative power only":                by_feature([5, 6, 7, 8, 9]),
    "Absolute power only":                by_feature([0, 1, 2, 3, 4]),
    "Time-domain + complexity only":             by_feature([14, 15, 16, 17, 18, 19]),
}
for _i, _r in enumerate(REGIONS):
    FEATSETS[f"{_r} only"] = by_region([_i])


# ---------- Data ----------
def load(task):
    lab = pd.read_csv(str(CLEAN_DATA_DIR / "subtype_labels.tsv"), sep="\t")
    m = {"PIGD": 0, "TD": 1}
    lab = lab[lab["subtype"].isin(m)].copy()
    lab["y"] = lab["subtype"].map(m).astype(int)
    ymap = dict(zip(lab["participant_id"], lab["y"]))
    fr = pd.read_csv(str(FEATURES_DIR / "features_rest.tsv"), sep="\t").set_index("participant_id")
    fw = pd.read_csv(str(FEATURES_DIR / "features_walk.tsv"), sep="\t").set_index("participant_id")
    subs = [s for s in ymap if s in fr.index and s in fw.index]
    return ymap, subs, fr.loc[subs], fw.loc[subs]


def folds_of(task):
    d = CLEAN_DATA_DIR / "cv_splits_subtype" / task
    out = []
    for k in range(5):
        def _l(n):
            return pd.read_csv(str(d / f"fold_{k}_{n}.tsv"), sep="\t")["participant_id"].tolist()
        out.append((_l("train"), _l("val"), _l("test")))
    return out


def macro_auc(y, p):
    a = []
    for c in (0, 1):
        t = (np.asarray(y) == c).astype(int)
        if t.sum() == 0 or t.sum() == len(t):
            continue
        a.append(roc_auc_score(t, np.asarray(p)[:, c]))
    return float(np.mean(a)) if a else np.nan


def oof(X, ymap, fold_list, idx=None):
    """Return the out-of-fold scores as {sub: P(TD)}; idx can restrict the feature columns."""
    cols = list(range(X.shape[1])) if idx is None else idx
    out = {}
    for tr, va, te in fold_list:
        tr = [s for s in tr if s in X.index]
        te = [s for s in te if s in X.index]
        if not tr or not te:
            continue
        A = X.loc[tr].values[:, cols].astype(float)
        B = X.loc[te].values[:, cols].astype(float)
        sc = RobustScaler().fit(A)
        m = ExtraTreesClassifier(n_estimators=500, random_state=42,
                                 class_weight="balanced", n_jobs=-1)
        m.fit(sc.transform(A), [ymap[s] for s in tr])
        pr = m.predict_proba(sc.transform(B))
        j1 = list(m.classes_).index(1)
        for k, s in enumerate(te):
            out[s] = float(pr[k, j1])
    return out


def boot_ci(y, s, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    y = np.asarray(y); s = np.asarray(s)
    vals = []
    for _ in range(n_boot):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(roc_auc_score(y[i], s[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ============================================================
# #1 Decisive control
# ============================================================
def part1(ymap, fw, folds):
    logger.info("\n--- #1 Decisive control: is it a muscle artefact? ---")
    rows = []
    for name, idx in FEATSETS.items():
        sc = oof(fw, ymap, folds, idx)
        subs = sorted(sc)
        y = [ymap[s] for s in subs]
        a = macro_auc(y, [[1 - sc[s], sc[s]] for s in subs])
        rows.append({"feature_set": name, "n_features": len(idx), "macro_auc": a})
        logger.info(f"  {name:<24} ({len(idx):>3} features)  AUC = {a:.4f}")
    base = rows[0]["macro_auc"]
    logger.info(f"  Baseline = {base:.4f}")
    return pd.DataFrame(rows), base


# ============================================================
# #2 Cross-condition transfer
# ============================================================
def part2(ymap, fr, fw, folds):
    logger.info("\n--- #2 Cross-condition transfer: shared or condition-specific? ---")
    res = {}
    for tag, Xtr, Xte in [("rest -> walk", fr, fw), ("walk -> rest", fw, fr)]:
        out = {}
        for tr, va, te in folds:
            tr = [s for s in tr if s in Xtr.index and s in Xte.index]
            te = [s for s in te if s in Xtr.index and s in Xte.index]
            if not tr or not te:
                continue
            A = Xtr.loc[tr].values.astype(float)
            B = Xte.loc[te].values.astype(float)
            sc = RobustScaler().fit(A)
            m = ExtraTreesClassifier(n_estimators=500, random_state=42,
                                     class_weight="balanced", n_jobs=-1)
            m.fit(sc.transform(A), [ymap[s] for s in tr])
            pr = m.predict_proba(sc.transform(B))
            j1 = list(m.classes_).index(1)
            for k, s in enumerate(te):
                out[s] = float(pr[k, j1])
        subs = sorted(out)
        y = [ymap[s] for s in subs]
        a = macro_auc(y, [[1 - out[s], out[s]] for s in subs])
        lo, hi = boot_ci(y, [out[s] for s in subs])
        res[tag] = (a, lo, hi, len(subs))
        logger.info(f"  {tag}: AUC = {a:.4f}  95% CI = [{lo:.3f}, {hi:.3f}]  (n={len(subs)})")

    logger.info("  Pre-declared criterion: lower bound > 0.50 => shared; upper bound < 0.55 => condition-specific; otherwise => inconclusive")
    for tag, (a, lo, hi, n) in res.items():
        if lo > 0.50:
            v = "shared"
        elif hi < 0.55:
            v = "condition-specific"
        else:
            v = "inconclusive"
        logger.info(f"    {tag}: {v}")
    return res


# ============================================================
# #3 Subsample stability
# ============================================================
def part3(ymap, fw, n_repeat=200, frac=0.75):
    logger.info(f"\n--- #3 Subsample stability: {n_repeat} repetitions x a random {int(frac*100)}% of the participants ---")
    subs = list(ymap.keys())
    y_all = np.array([ymap[s] for s in subs])
    rng = np.random.RandomState(42)
    aucs = []
    for it in range(n_repeat):
        # stratified sampling, so that both classes are present in the subsample
        idx = []
        for c in (0, 1):
            ci = np.where(y_all == c)[0]
            k = max(3, int(round(len(ci) * frac)))
            idx.extend(rng.choice(ci, k, replace=False).tolist())
        idx = np.array(sorted(idx))
        sub = [subs[i] for i in idx]
        yy = y_all[idx]
        k = max(2, min(5, int(min(np.bincount(yy)))))
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42 + it)
        sc = {}
        for tr_i, te_i in skf.split(sub, yy):
            tr = [sub[i] for i in tr_i]; te = [sub[i] for i in te_i]
            A = fw.loc[tr].values.astype(float)
            B = fw.loc[te].values.astype(float)
            s = RobustScaler().fit(A)
            m = ExtraTreesClassifier(n_estimators=300, random_state=42,
                                     class_weight="balanced", n_jobs=-1)
            m.fit(s.transform(A), yy[tr_i])
            pr = m.predict_proba(s.transform(B))
            j1 = list(m.classes_).index(1)
            for kk, sid in enumerate(te):
                sc[sid] = float(pr[kk, j1])
        keys = sorted(sc)
        aucs.append(macro_auc([ymap[s] for s in keys],
                              [[1 - sc[s], sc[s]] for s in keys]))
    aucs = np.array(aucs)
    q5, med, q95 = np.percentile(aucs, [5, 50, 95])
    logger.info(f"  Median = {med:.4f}   5-95% = [{q5:.4f}, {q95:.4f}]")
    logger.info(f"  Share of subsamples with AUC > 0.65 = {(aucs > 0.65).mean()*100:.1f}%")
    logger.info(f"  Share of subsamples with AUC > 0.50 = {(aucs > 0.50).mean()*100:.1f}%")
    return aucs, (q5, med, q95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pigd_td")
    ap.add_argument("--repeats", type=int, default=200)
    args = ap.parse_args()

    ymap, subs, fr, fw = load(args.task)
    folds = folds_of(args.task)
    logger.info("=" * 60)
    logger.info(f"artefact_controls  task={args.task}  n={len(subs)}")
    logger.info("=" * 60)

    df1, base = part1(ymap, fw, folds)
    res2 = part2(ymap, fr, fw, folds)
    aucs, (q5, med, q95) = part3(ymap, fw, args.repeats)

    out = RESULT_DIR / "subtype" / f"{args.task}_robustness"
    out.mkdir(parents=True, exist_ok=True)
    df1.to_csv(str(out / "artifact_controls.csv"), index=False)
    pd.DataFrame([{"transfer": k, "macro_auc": v[0], "ci_lo": v[1], "ci_hi": v[2]}
                  for k, v in res2.items()]).to_csv(str(out / "cross_condition.csv"), index=False)
    np.save(str(out / "subsample_aucs.npy"), aucs)

    # Interpretation
    low = df1.loc[df1.feature_set == "Low frequencies only (<= 13 Hz)", "macro_auc"].iloc[0]
    noft = df1.loc[df1.feature_set == "Drop frontal + temporal (EMG sources)", "macro_auc"].iloc[0]
    rel = df1.loc[df1.feature_set == "Relative power only", "macro_auc"].iloc[0]
    abso = df1.loc[df1.feature_set == "Absolute power only", "macro_auc"].iloc[0]
    logger.info("\n--- #1 Interpretation (pre-declared criteria) ---")
    c1 = low > 0.60
    c2 = noft > 0.60
    c3 = rel > abso
    logger.info(f"  (a) low frequencies (<= 13 Hz) still discriminative: {low:.4f}  -> {'pass' if c1 else 'fail'}")
    logger.info(f"  (b) frontal + temporal (EMG sources) removed, still discriminative: {noft:.4f}  -> {'pass' if c2 else 'fail'}")
    logger.info(f"  (c) relative power ({rel:.4f}) > absolute power ({abso:.4f}) -> {'pass' if c3 else 'fail'}")
    verdict = "all three checks pass => not carried by EMG or broadband amplitude, usable as the main task" if (c1 and c2 and c3) \
        else "at least one control failed => treat as an artefact and weaken the main conclusion"
    logger.info(f"  Verdict: {verdict}")

    rows = [{"check": "low frequencies <= 13 Hz still discriminative", "value": low, "pass": bool(c1)},
            {"check": "frontal + temporal removed, still discriminative", "value": noft, "pass": bool(c2)},
            {"check": "relative power > absolute power", "value": rel - abso, "pass": bool(c3)}]
    pd.DataFrame(rows).to_csv(str(out / "verdict.csv"), index=False)

    L = [f"# {args.task} - decisive controls and robustness", "",
         "## #1 Decisive control (is it a muscle artefact)", "",
         "| Feature set | Features | macro-AUC |", "|---|---|---|"]
    for _, r in df1.iterrows():
        L.append(f"| {r['feature_set']} | {r['n_features']} | {r['macro_auc']:.4f} |")
    L += ["", "Pre-declared criteria: low frequencies survive + signal in non-artefact regions + relative power survives => usable as the main task", "",
          f"- (a) low frequencies only (<= 13 Hz): {low:.4f} -> {'pass' if c1 else 'fail'}",
          f"- (b) frontal + temporal regions dropped (EMG sources): {noft:.4f} -> {'pass' if c2 else 'fail'}",
          f"- (c) relative power {rel:.4f} vs absolute power {abso:.4f} -> {'pass' if c3 else 'fail'}", "",
          f"**{verdict}**", "",
          "## #2 Cross-condition transfer", "", "| Direction | macro-AUC | 95% CI |", "|---|---|---|"]
    for k, (a, lo, hi, n) in res2.items():
        v = "shared" if lo > 0.50 else ("condition-specific" if hi < 0.55 else "inconclusive")
        L.append(f"| {k} | {a:.4f} | [{lo:.3f}, {hi:.3f}] — {v} |")
    L += ["", "## #3 Subsample stability", "",
          f"- {len(aucs)} repetitions, each with a random 75% of the participants",
          f"- median {med:.4f}, 5-95% [{q5:.4f}, {q95:.4f}]",
          f"- share with AUC > 0.65: {(aucs > 0.65).mean()*100:.1f}%", ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    logger.info(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
