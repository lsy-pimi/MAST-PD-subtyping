"""
artefact_controls.py — 回答三个问题

  #1 判决性控制: 行走态 EEG 的亚型判别信号**是不是肌电伪迹**?
      (a) 频带限制: 丢 gamma(30-40Hz) / 只留 δθα(≤13Hz)
      (b) 区域分解: 丢额区+颞区(肌电源) / 逐区域单跑
      (c) 相对功率 vs 绝对功率
      ★ 预声明判据: 低频存活 + 非伪迹区有信号 + 相对功率存活 => 可作主任务;
        任一失败即判为伪迹/宽带幅度承载。

  #2 跨条件迁移: walk 的信号是与 rest **共享**, 还是**条件特异**?
      判据(预声明): 跨条件 AUC 的 95% CI
        下限 > 0.50  => 两条件共享判别信号
        上限 < 0.55  => 条件特异(融合增益只是数据变多)
        其余         => 不可判

  #3 子样本稳定性: 效果是否依赖少数几个被试?
      随机取 75% 被试重复 200 次, 看折外 macro-AUC 的分布

特征布局 (120 维, 来自 features.extract_all_features):
    6 个空间块 × 20 维, 块序 = [global, frontal, central, parietal, temporal, occipital]
    块内 20 维 = [abs δθαβγ(0-4), rel δθαβγ(5-9), θ/β(10), α/β(11),
                  非周期2(12-13), 时域4(14-17), 复杂度2(18-19)]

用法:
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


# ---------- 特征索引工具 ----------
def by_feature(j_list):
    """取所有空间块内的第 j 类特征。"""
    return [r * N_FEAT + j for r in range(N_BLK) for j in j_list]


def by_region(r_list):
    return [r * N_FEAT + j for r in r_list for j in range(N_FEAT)]


def drop_feature(j_list):
    return [i for i in range(N_BLK * N_FEAT) if (i % N_FEAT) not in j_list]


def drop_region(r_list):
    return [i for i in range(N_BLK * N_FEAT) if (i // N_FEAT) not in r_list]


FEATSETS = {
    "全部特征(基线)":            list(range(120)),
    "去 gamma(30-40Hz)":        drop_feature([4, 9]),
    "仅低频 δθα (≤13 Hz)":      by_feature([0, 1, 2, 5, 6, 7]),
    "去额区+颞区(肌电源)":       drop_region([1, 4]),
    "仅相对功率":                by_feature([5, 6, 7, 8, 9]),
    "仅绝对功率":                by_feature([0, 1, 2, 3, 4]),
    "仅时域+复杂度":             by_feature([14, 15, 16, 17, 18, 19]),
}
for _i, _r in enumerate(REGIONS):
    FEATSETS[f"仅{_r}区"] = by_region([_i])


# ---------- 数据 ----------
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
    """返回 {sub: P(TD)} 折外分数; idx 可限制特征列。"""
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
# #1 判决性控制
# ============================================================
def part1(ymap, fw, folds):
    logger.info("\n--- #1 判决性控制：是不是肌电伪迹？---")
    rows = []
    for name, idx in FEATSETS.items():
        sc = oof(fw, ymap, folds, idx)
        subs = sorted(sc)
        y = [ymap[s] for s in subs]
        a = macro_auc(y, [[1 - sc[s], sc[s]] for s in subs])
        rows.append({"feature_set": name, "n_features": len(idx), "macro_auc": a})
        logger.info(f"  {name:<24} ({len(idx):>3} 维)  AUC = {a:.4f}")
    base = rows[0]["macro_auc"]
    logger.info(f"  基线 = {base:.4f}")
    return pd.DataFrame(rows), base


# ============================================================
# #2 跨条件迁移
# ============================================================
def part2(ymap, fr, fw, folds):
    logger.info("\n--- #2 跨条件迁移：共享 还是 条件特异？---")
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

    logger.info("  判据(预声明): 下限>0.50 => 共享; 上限<0.55 => 条件特异; 其余 => 不可判")
    for tag, (a, lo, hi, n) in res.items():
        if lo > 0.50:
            v = "共享"
        elif hi < 0.55:
            v = "条件特异"
        else:
            v = "不可判"
        logger.info(f"    {tag}: {v}")
    return res


# ============================================================
# #3 子样本稳定性
# ============================================================
def part3(ymap, fw, n_repeat=200, frac=0.75):
    logger.info(f"\n--- #3 子样本稳定性：{n_repeat} 次 × 随机 {int(frac*100)}% 被试 ---")
    subs = list(ymap.keys())
    y_all = np.array([ymap[s] for s in subs])
    rng = np.random.RandomState(42)
    aucs = []
    for it in range(n_repeat):
        # 分层抽样, 保证子样本里两类都有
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
    logger.info(f"  中位数 = {med:.4f}   5-95% = [{q5:.4f}, {q95:.4f}]")
    logger.info(f"  AUC > 0.65 的子样本占比 = {(aucs > 0.65).mean()*100:.1f}%")
    logger.info(f"  AUC > 0.50 的子样本占比 = {(aucs > 0.50).mean()*100:.1f}%")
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

    # 判读
    low = df1.loc[df1.feature_set == "仅低频 δθα (≤13 Hz)", "macro_auc"].iloc[0]
    noft = df1.loc[df1.feature_set == "去额区+颞区(肌电源)", "macro_auc"].iloc[0]
    rel = df1.loc[df1.feature_set == "仅相对功率", "macro_auc"].iloc[0]
    abso = df1.loc[df1.feature_set == "仅绝对功率", "macro_auc"].iloc[0]
    logger.info("\n--- #1 判读（预声明判据）---")
    c1 = low > 0.60
    c2 = noft > 0.60
    c3 = rel > abso
    logger.info(f"  (a) 低频(≤13Hz)仍可判别: {low:.4f}  -> {'通过' if c1 else '失败'}")
    logger.info(f"  (b) 去掉额+颞(肌电源)仍可判别: {noft:.4f}  -> {'通过' if c2 else '失败'}")
    logger.info(f"  (c) 相对功率({rel:.4f}) > 绝对功率({abso:.4f}) -> {'通过' if c3 else '失败'}")
    verdict = "三条全通过 => 不是肌电/宽带幅度承载，可作主任务" if (c1 and c2 and c3) \
        else "有控制未通过 => 需按伪迹处理，主结论需削弱"
    logger.info(f"  结论: {verdict}")

    rows = [{"check": "低频<=13Hz仍可判别", "value": low, "pass": bool(c1)},
            {"check": "去额+颞仍可判别", "value": noft, "pass": bool(c2)},
            {"check": "相对功率>绝对功率", "value": rel - abso, "pass": bool(c3)}]
    pd.DataFrame(rows).to_csv(str(out / "verdict.csv"), index=False)

    L = [f"# {args.task} — 判决性控制与稳健性", "",
         "## #1 判决性控制（是不是肌电伪迹）", "",
         "| 特征集 | 维数 | macro-AUC |", "|---|---|---|"]
    for _, r in df1.iterrows():
        L.append(f"| {r['feature_set']} | {r['n_features']} | {r['macro_auc']:.4f} |")
    L += ["", "预声明判据：低频存活 + 非伪迹区有信号 + 相对功率存活 => 可作主任务", "",
          f"- (a) 仅低频 δθα (≤13 Hz): {low:.4f} → {'通过' if c1 else '失败'}",
          f"- (b) 去额区+颞区(肌电源): {noft:.4f} → {'通过' if c2 else '失败'}",
          f"- (c) 相对功率 {rel:.4f} vs 绝对功率 {abso:.4f} → {'通过' if c3 else '失败'}", "",
          f"**{verdict}**", "",
          "## #2 跨条件迁移", "", "| 方向 | macro-AUC | 95% CI |", "|---|---|---|"]
    for k, (a, lo, hi, n) in res2.items():
        v = "共享" if lo > 0.50 else ("条件特异" if hi < 0.55 else "不可判")
        L.append(f"| {k} | {a:.4f} | [{lo:.3f}, {hi:.3f}] — {v} |")
    L += ["", "## #3 子样本稳定性", "",
          f"- 重复 {len(aucs)} 次，每次随机取 75% 被试",
          f"- 中位数 {med:.4f}，5–95% [{q5:.4f}, {q95:.4f}]",
          f"- AUC > 0.65 的比例 {(aucs > 0.65).mean()*100:.1f}%", ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    logger.info(f"\n结果保存至 {out}")


if __name__ == "__main__":
    main()
