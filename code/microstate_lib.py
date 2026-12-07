"""
microstate_lib.py — 让行走态 macro-AUC 超过 0.760 的两种改进

观察（来自 30_）：朴素拼接 Spectral(0.760) + MAST-15(0.713) 反而降到 0.734，
因为微状态条件维度在行走态有噪声，直接拼接到强谱信号上会稀释后者。

两种改进（均保持 折叠内模板 / 被试独立 / pooled OOF 协议）：
  A) MAST-dev：每 (微状态×区×带) 的相对功率 减去 该被试的「边际」谱 (rel 跨微状态平均)，
     只保留「微状态特有的谱调制」（即 Meng 关心的微状态拓扑，但用比值偏差表示，抗肌电）。
     这比直接用条件功率更「正交」于谱基线，理论上更易互补。
  B) 概率级集成：分别训练 Spectral 与 MAST-15 两个 ET，对其 OOF 概率取平均。
     避免把噪声维度直接喂入同一棵树稀释谱信号。

报告（K=4，ET + LogReg）：
  Spectral / MAST-15 / MAST-dev / Fusion(S+dev) / Ensemble(Spectral ∨ MAST-15)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import CLEAN_DATA_DIR, RESULT_DIR, setup_logger

logger = setup_logger("microstate_lib")
MS = CLEAN_DATA_DIR / "microstate_cache"
FE = CLEAN_DATA_DIR / "features"
SF = 64

BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0),
         "alpha": (8.0, 13.0), "beta": (13.0, 20.0)}
REGION_MAP = {
    "frontal":   ["Fp1", "Fp2", "F3", "F4", "Fz", "F5", "F6", "F7", "F8", "F9", "F10",
                  "AF3", "AF4", "AFz", "F1", "F2"],
    "central":   ["Cz", "C1", "C2", "C3", "C4", "C5", "C6",
                  "FC1", "FC2", "FC3", "FC4", "FC5", "FC6", "FCz"],
    "parietal":  ["Pz", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10",
                  "CP1", "CP2", "CP5", "CP6"],
    "temporal":  ["T7", "T8", "T9", "T10", "FT7", "FT8", "TP7", "TP8", "TP9", "TP10"],
    "occipital": ["O1", "O2", "Oz", "PO3", "PO4", "POz"],
}
REGION_NAMES = list(REGION_MAP.keys())


def _hemi(ch):
    if ch.endswith("z"):
        return "M"
    digs = [c for c in ch if c.isdigit()]
    if not digs:
        return "M"
    return "L" if int(digs[-1]) % 2 == 1 else "R"


def build_region_index():
    df = pd.read_csv(str(CLEAN_DATA_DIR / "target_montage.tsv"), sep="\t")
    mont = df.sort_values("order")["channel"].tolist()
    anat_of = {ch: r for r, chs in REGION_MAP.items() for ch in chs}
    names = [f"{a}_{h}" for a in REGION_NAMES for h in ("L", "R", "M")]
    pos = {n: i for i, n in enumerate(names)}
    idx = [pos[f"{anat_of.get(ch, 'occipital')}_{_hemi(ch)}"] for ch in mont]
    assert len(idx) == 60 and all(i >= 0 for i in idx)
    return idx, names


def learn_templates(maps, K, seed=42):
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(maps)
    C = km.cluster_centers_
    C -= C.mean(axis=1, keepdims=True)
    C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
    return C.astype(np.float32)


def backfit(Xd, T):
    Xn = Xd - Xd.mean(axis=0, keepdims=True)
    nrm = np.linalg.norm(Xn, axis=0, keepdims=True)
    Xn = Xn / np.maximum(nrm, 1e-12)
    return np.argmax(np.abs(T @ Xn), axis=0)


def _bandpass(x, lo, hi, order=4):
    ny = SF / 2.0
    lo, hi = max(lo, 0.1), min(hi, ny - 0.01)
    sos = butter(order, [lo / ny, hi / ny], btype="band", output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def subject_mast(X, T, K, reg_idx, n_r):
    """返回 rel (K*nb*nr,) 与 dev (K*nb*nr,) = rel - 跨微状态平均的边际谱。"""
    W, C, Tt = X.shape
    nb = len(BANDS)
    rel = np.zeros((K, nb, C))
    occ = np.zeros(K)
    for w in range(W):
        xw = X[w]
        lab = backfit(xw, T)
        pw = np.stack([_bandpass(xw, lo, hi) ** 2 for lo, hi in BANDS.values()], axis=0)
        for k in range(K):
            m = (lab == k)
            if m.sum() == 0:
                continue
            rel[k] += pw[:, :, m].mean(axis=-1)
            occ[k] += m.sum()
    tot = rel.sum(axis=1, keepdims=True)
    rel = rel / np.maximum(tot, 1e-12)
    # 边际谱：按占用时间加权平均，再跨带归一（与 rel 同尺度）
    marg = (rel * occ[:, None, None]).sum(axis=0, keepdims=True) / max(occ.sum(), 1e-12)
    marg = marg / np.maximum(marg.sum(axis=1, keepdims=True), 1e-12)
    dev = rel - marg
    out_rel = np.zeros((K, nb, n_r))
    out_dev = np.zeros((K, nb, n_r))
    for ri in range(n_r):
        cols = [c for c in range(C) if reg_idx[c] == ri]
        if cols:
            out_rel[:, :, ri] = rel[:, :, cols].mean(axis=-1)
            out_dev[:, :, ri] = dev[:, :, cols].mean(axis=-1)
    return out_rel.reshape(-1), out_dev.reshape(-1)


def load_labels():
    m = {"PIGD": 0, "TD": 1}
    lab = pd.read_csv(str(CLEAN_DATA_DIR / "subtype_labels.tsv"), sep="\t")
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


def macro_auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    v = []
    for c in np.unique(y):
        t = (y == c).astype(int)
        if t.sum() == 0 or t.sum() == len(t):
            continue
        v.append(roc_auc_score(t, s if c == 1 else -s))
    return float(np.mean(v)) if v else np.nan


def run_families(cond, K, fold_idx, subs, ymap, reg_idx, n_r, sp_dict, model, seed=42):
    sp_sc = np.full(len(subs), np.nan)
    m15alone_sc = np.full(len(subs), np.nan)
    m15_sc = np.full(len(subs), np.nan)
    mdev_sc = np.full(len(subs), np.nan)
    for tr_i, te_i in fold_idx:
        tr_s = [subs[i] for i in tr_i]
        te_s = [subs[i] for i in te_i]
        maps = []
        for s in tr_s:
            f = MS / f"{s}.npz"
            if f.exists():
                d = np.load(str(f))
                if f"{cond}_maps" in d and len(d[f"{cond}_maps"]):
                    maps.append(d[f"{cond}_maps"])
        if not maps:
            continue
        T = learn_templates(np.vstack(maps), K, seed)

        def feats(s):
            f = MS / f"{s}.npz"
            rel, dev = subject_mast(np.load(str(f))[f"{cond}_data"], T, K, reg_idx, n_r)
            sp = sp_dict[cond][s]
            return sp, rel, dev

        rows = {}
        for tag, ss in (("tr", tr_s), ("te", te_s)):
            Xsp, Xr, Xd, Y = [], [], [], []
            for s in ss:
                if s not in sp_dict[cond]:
                    continue
                sp, rel, dev = feats(s)
                Xsp.append(sp); Xr.append(rel); Xd.append(dev); Y.append(ymap[s])
            rows[tag] = (np.array(Xsp), np.array(Xr), np.array(Xd), np.array(Y))

        def fit_predict(Xtr, Xte, ytr):
            sc = RobustScaler().fit(Xtr)
            if model == "logreg":
                clf = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)
            else:
                clf = ExtraTreesClassifier(n_estimators=500, random_state=seed,
                                           class_weight="balanced", n_jobs=-1)
            clf.fit(sc.transform(Xtr), ytr)
            pr = clf.predict_proba(sc.transform(Xte))
            return pr[:, list(clf.classes_).index(1)]

        sp_sc[te_i] = fit_predict(rows["tr"][0], rows["te"][0], rows["tr"][3])
        m15alone_sc[te_i] = fit_predict(rows["tr"][1], rows["te"][1], rows["tr"][3])
        m15_sc[te_i] = fit_predict(np.concatenate([rows["tr"][0], rows["tr"][1]], 1),
                                  np.concatenate([rows["te"][0], rows["te"][1]], 1), rows["tr"][3])
        mdev_sc[te_i] = fit_predict(np.concatenate([rows["tr"][0], rows["tr"][2]], 1),
                                   np.concatenate([rows["te"][0], rows["te"][2]], 1), rows["tr"][3])
    yv = np.array([ymap[s] for s in subs])
    out = {}
    for name, sc in (("Spectral", sp_sc), ("MAST-15-alone", m15alone_sc),
                     ("MAST-15(fusion)", m15_sc), ("Fusion(S+dev)", mdev_sc)):
        ok = ~np.isnan(sc)
        out[name] = macro_auc(yv[ok], sc[ok])
    # 概率级集成：Spectral ∨ MAST-15(alone) —— 两个真正不同的分支
    both = ~np.isnan(sp_sc) & ~np.isnan(m15alone_sc)
    ens = (sp_sc[both] + m15alone_sc[both]) / 2.0
    out["Ensemble(S∨MAST-15)"] = macro_auc(yv[both], ens)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ks", type=int, nargs="+", default=[4])
    ap.add_argument("--models", nargs="+", default=["et", "logreg"])
    args = ap.parse_args()

    logger.info("=" * 70)
    logger.info("31_ 微状态偏差融合 — 目标 行走态 > 0.760")
    logger.info("=" * 70)
    reg_idx, reg_names = build_region_index()
    n_r = len(reg_names)
    ymap = load_labels()
    folds = folds_of("pigd_td")
    allsub = sorted(set(sum([[s for s in f[0]] + [s for s in f[2]] for f in folds], [])))
    subs = [s for s in allsub if s in ymap]
    pos = {s: i for i, s in enumerate(subs)}
    fold_idx = []
    for tr, va, te in folds:
        tr_i = np.array([pos[s] for s in tr if s in pos])
        te_i = np.array([pos[s] for s in te if s in pos])
        if len(tr_i) and len(te_i):
            fold_idx.append((tr_i, te_i))
    sp_dict = {}
    for cond in ("rest", "walk"):
        df = pd.read_csv(str(FE / f"features_{cond}.tsv"), sep="\t").set_index("participant_id")
        sp_dict[cond] = {pid: df.loc[pid].values.astype(float) for pid in df.index}
    logger.info(f"n = {len(subs)}  n_region = {n_r}")

    out = RESULT_DIR / "mast_plus"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "mast_dev_results.csv"
    cols = ["K", "model", "condition"] + ["Spectral", "MAST-15-alone",
                                          "MAST-15(fusion)", "Fusion(S+dev)",
                                          "Ensemble(S∨MAST-15)"]
    with open(str(csv_path), "w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")

    for K in args.Ks:
        for model in args.models:
            for cond in ("rest", "walk"):
                r = run_families(cond, K, fold_idx, subs, ymap, reg_idx, n_r, sp_dict, model)
                row = {"K": K, "model": model, "condition": cond,
                       "Spectral": r["Spectral"], "MAST-15-alone": r["MAST-15-alone"],
                       "MAST-15(fusion)": r["MAST-15(fusion)"],
                       "Fusion(S+dev)": r["Fusion(S+dev)"],
                       "Ensemble(S∨MAST-15)": r["Ensemble(S∨MAST-15)"]}
                with open(str(csv_path), "a", encoding="utf-8") as fh:
                    fh.write("\t".join(str(row[c]) for c in cols) + "\n")
                logger.info(f"  K={K} {model:<7} {cond:<5}  Spectral={r['Spectral']:.4f}  "
                            f"MAST-15(alone)={r['MAST-15-alone']:.4f}  "
                            f"Ensemble={r['Ensemble(S∨MAST-15)']:.4f}")

    df = pd.read_csv(str(csv_path), sep="\t")
    logger.info("\n=== 结果 (K=4, ExtraTrees) ===")
    logger.info("\n" + df[df.K == 4].round(4).to_string())
    bw = df[(df.condition == "walk") & (df.model == "et")]["Ensemble(S∨MAST-15)"].max()
    logger.info(f"\n行走态 ET 集成最佳 = {bw:.4f}  -> 目标 0.760 {'达成' if bw > 0.760 else '未达成'}")


if __name__ == "__main__":
    main()
