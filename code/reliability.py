"""
reliability.py — 分类器分数的拆半可靠性 + 去噪天花板

为什么做这一步:
    观测到 macro-BA 0.72 之后，有两种互斥解释:
        (a) 效应本身就这么大(真·中等效应)
        (b) 真实效应更大，但被测量噪声压低了(测不准)
    拆半可靠性能把两者分开，并给出"再多测也最多能到多少"的上界。

方法（按 leakage 审计步骤 13.2）:
    * 拆法用**奇偶窗**（不是前后半）—— 前后半会混入慢漂移/警觉度下降，低估可靠性
    * 关键量是**分类器分数**的可靠性，不是特征的可靠性
      （绝对功率类特征含被试级增益因子，两半间完美复现，会把可靠性抬得很高却不携带判别信息）
    * 分数必须是**折外分数**（样本不在其训练折内）—— 样本内可靠性其实是个过拟合探测器
    * A、B 两半用同一套折划分；另报"交叉种子"口径作保守下限
    * Spearman-Brown 外推:  ρ_full = 2r/(1+r)； ρ(kT) = k·ρ/(1+(k-1)ρ)
    * 去噪天花板:  BA_ceiling = Φ( Φ⁻¹(BA_obs) / √ρ )      ⚠ 仅适用于二分类

用法:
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

BA_OBS = 0.7236      # ExtraTrees + walk 特征 的 pooled OOF macro-BA（来自 13/15 脚本）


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
    k = max(2, min(5, n_min))          # 小样本时自动降折数, 避免 ValueError
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(list(np.array(subs)[tr]), [], list(np.array(subs)[te]))
            for tr, te in skf.split(subs, y)]


# ============================================================
# 1. 奇偶窗拆半特征
# ============================================================
def build_half_features(subs, target_chs, view, limit=0):
    """对每个被试, 取 walk(或 rest) 窗口的奇数/偶数下标, 分别提特征。"""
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
        A, B = w[0::2], w[1::2]                    # 奇偶窗
        fa[s] = m02.extract_all_features(A, target_chs, sf)
        fb[s] = m02.extract_all_features(B, target_chs, sf)
        used.append(s)
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            logger.info(f"  拆半特征进度 {i+1}/{len(subs)}  "
                        f"({el:.0f}s, 预计剩余 {el/(i+1)*(len(subs)-i-1):.0f}s)")
        if limit and len(used) >= limit:
            break
    return pd.DataFrame(fa).T, pd.DataFrame(fb).T, used


# ============================================================
# 2. 折外决策分数
# ============================================================
def oof_scores(X, labels_map, fold_list):
    """返回 {sub_id: P(TD)} 的折外分数。"""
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

    logger.info("\n--- 1. 奇偶窗拆半特征提取（这一步最慢）---")
    FA, FB, used = build_half_features(subs, target_chs, args.view, args.limit)
    logger.info(f"  完成 {len(used)} 人, 特征维度 {FA.shape[1]}")

    sub_list = [s for s in used if s in labels_map]
    y = np.array([labels_map[s] for s in sub_list])
    f_same = folds_of(args.task)
    f_same = [(tr, va, [s for s in te if s in sub_list]) for tr, va, te in f_same]
    f_cross = own_folds(sub_list, y, seed=7)

    logger.info("\n--- 2. 折外决策分数 ---")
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

    logger.info(f"  同折划分: r_half = {r_same:.4f}  (n={len(common)})")
    logger.info(f"  交叉种子: r_half = {r_cross:.4f}  (n={len(common_c)})")
    r_use = min(r_same, r_cross)          # 保守口径
    logger.info(f"  → 采用保守值 r_half = {r_use:.4f}")

    rho = 2 * r_use / (1 + r_use)
    logger.info(f"  Spearman-Brown 外推到全时长: rho = {rho:.4f}")

    logger.info("\n--- 3. 去噪天花板 ---")
    logger.info(f"  观测 BA_obs = {BA_OBS:.4f}   (⚠ 该公式仅适用于二分类)")
    z = norm.ppf(BA_OBS)
    rows = []
    for k in [1, 2, 4, 8]:
        rk = k * rho / (1 + (k - 1) * rho)
        ceil = norm.cdf(z / np.sqrt(rk))
        rows.append({"倍率": f"{k}×", "rho": rk, "BA_ceiling": ceil})
        logger.info(f"  时长 {k:>1}× : rho={rk:.4f}  BA_ceiling={ceil:.4f}")

    # 判读
    c1 = rows[0]["BA_ceiling"]
    logger.info("\n--- 4. 判读 ---")
    if rho >= 0.9:
        qual = "优秀"
    elif rho >= 0.75:
        qual = "良好"
    elif rho >= 0.6:
        qual = "一般"
    else:
        qual = "差"
    logger.info(f"  分数可靠性 rho = {rho:.4f} ({qual})")
    logger.info(f"  天花板 BA ≤ {c1:.4f}（即使用无限长的记录也无法超过）")
    logger.info(f"  观测 BA = {BA_OBS:.4f}  →  与天花板的距离 = {c1 - BA_OBS:+.4f}")
    if c1 - BA_OBS < 0.02:
        logger.info("  ⇒ 天花板几乎贴着观测值: 测量噪声不是限制因素, "
                    "效应本身就是这个量级（真·中等效应）")
    else:
        logger.info("  ⇒ 天花板明显高于观测值: 延长/降噪还有空间")

    out_dir = RESULT_DIR / "subtype" / f"{args.task}_reliability_{args.view}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"metric": "r_half_same_folds", "value": r_same},
                  {"metric": "r_half_cross_seed", "value": r_cross},
                  {"metric": "r_half_used(保守)", "value": r_use},
                  {"metric": "rho_full(SB外推)", "value": rho},
                  {"metric": "BA_obs", "value": BA_OBS},
                  {"metric": "BA_ceiling", "value": c1}]) \
      .to_csv(str(out_dir / "reliability.csv"), index=False)
    pd.DataFrame(rows).to_csv(str(out_dir / "ceiling_by_length.csv"), index=False)
    pd.DataFrame({"participant_id": common, "score_A": a, "score_B": b}) \
      .to_csv(str(out_dir / "split_half_scores.csv"), index=False)

    L = [f"# {args.task} / {args.view} — 拆半可靠性与去噪天花板", "",
         "| 量 | 值 |", "|---|---|",
         f"| r_half（同折划分） | {r_same:.4f} |",
         f"| r_half（交叉种子，保守） | {r_cross:.4f} |",
         f"| r_half（采用） | {r_use:.4f} |",
         f"| rho_full（SB 外推到全时长） | {rho:.4f} |",
         f"| BA_obs | {BA_OBS:.4f} |",
         f"| BA_ceiling | {c1:.4f} |", "",
         "## 时长外推", "", "| 记录倍率 | rho | BA_ceiling |", "|---|---|---|"]
    for r in rows:
        L.append(f"| {r['倍率']} | {r['rho']:.4f} | {r['BA_ceiling']:.4f} |")
    L += ["", f"分数可靠性 rho={rho:.4f}（{qual}）。",
          f"天花板 BA ≤ {c1:.4f}，观测 BA = {BA_OBS:.4f}，距离 {c1-BA_OBS:+.4f}。", "",
          "⚠ BA_ceiling = Φ(Φ⁻¹(BA_obs)/√ρ) 仅适用于二分类（锚点 0.5）。"]
    (out_dir / "summary.md").write_text("\n".join(L), encoding="utf-8")
    logger.info(f"\n结果保存至 {out_dir}")


if __name__ == "__main__":
    main()
