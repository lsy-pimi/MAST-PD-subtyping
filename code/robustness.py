# -*- coding: utf-8 -*-
"""
robustness.py — 新立论（条件 × 任务交互）投稿前的三项稳健性检验

背景：主协议已定为 LOSO + balanced L2-LR（loso_main.py）。落盘数字显示
  任务A PIGD vs TD : Spectral120  rest 0.482 -> walk 0.701  (+0.219, p=0.0012)
  任务B HC vs PD   : Spectral120  rest 0.739 -> walk 0.706  (-0.033, p=0.60)
即"最优条件随任务反转"。这条是新的立论主轴，因此必须堵住三个可预见的审稿质疑：

  ① stab   rest=0.482 低于随机，会不会只是 120 维小样本下 LR 的噪声/正则敏感？
           -> C 网格 × 多种子 × 标签置换检验（同一 LOSO 协议）
  ② win    walk 窗数 2~297、15 人 |rest-walk|>10，条件增益会不会是数据量差异？
           -> 窗数匹配子样本重跑 + 分数与窗数的 Spearman 相关
  ③ ladder 交互是否只在严格协议下成立？
           -> 同一批特征的三级协议阶梯：窗级随机划分(有泄漏) / 被试级5折 / LOSO

只使用被试级谱特征（Spectral120 / Spectral30），不含 MAST/微状态动态：
这两族不需要折内模板，计算便宜且正是承载交互结论的特征族。
③ 的窗级特征由 features 的同一套提取函数逐窗产出，并自检"跨窗均值
== 已落盘的 subjects 级特征行"，保证三级阶梯用的是完全相同的特征定义。

输出：06_结果_nomuscle/robustness/
  stab_Cgrid.csv      ① C × seed × 任务 × 条件 × 特征族 的 LOSO AUC
  stab_perm.csv       ① 置换检验：观测 AUC、置换零分布分位、双侧 p
  win_subject.tsv     ② 每被试窗数 + OOF 分数（合并表，可复查）
  win_subset.csv      ② 各匹配子样本的 LOSO AUC 与 walk−rest 配对检验
  ladder.csv          ③ 三级协议阶梯 AUC
用法：
  python robustness.py                      # 三项全跑
  python robustness.py --part stab,win      # 只跑其中两项
  python robustness.py --perm 100           # 减少置换次数（默认 200）
  python robustness.py --rebuild-wfeat      # 强制重算窗级特征缓存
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


d02 = _load("features.py")     # 逐窗特征函数 / load_participant_cache / to_microvolt
m31 = _load("microstate_lib.py")  # load_labels（PIGD/TD）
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


# ---------------------------------------------------------------- 数据 ----------
def load_features(cond):
    df = pd.read_csv(FE / f"features_{cond}.tsv", sep="\t").set_index("participant_id")
    return {pid: df.loc[pid].values.astype(float) for pid in df.index}, list(df.columns)


def tasks(smoke=0):
    """两个任务的被试集与标签，取法与 loso_main 完全一致。"""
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
    """被试级留一 -> 每人一个 out-of-fold 概率（折内拟合 RobustScaler，与主协议一致）。"""
    n = len(y)
    s = np.full(n, np.nan)
    for te in range(n):
        tr = [i for i in range(n) if i != te]
        if len(np.unique(y[tr])) < 2:          # 训练折单类（小样本冒烟时会发生），该折不计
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


# ---------------------------------------------------------------- ① stab ----------
def part_stab(perm_n, smoke=0):
    tasks_map, sp_r, sp_w, _ = tasks(smoke)
    C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    SEED_GRID = [0, 1, 7, 42, 2025]
    fams = {"Spectral120": slice(None), "Spectral30": rel30()}

    rows, prows = [], []
    for tname, (subs, y) in tasks_map.items():
        if len(np.unique(y)) < 2:
            logger.warning(f"  [{tname}] 标签单一类别，跳过")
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

                # 置换检验：打乱标签重跑同一 LOSO 协议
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


# ---------------------------------------------------------------- ② win -------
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

        # 每被试：窗数 + 两个条件下的 OOF 分数（供复查与作图）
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
            # 分数与窗数的 Spearman（是否"窗越多分越高"）
            for cond, key in (("rest", f"{fname}_rest"), ("walk", f"{fname}_walk")):
                rho, pv = spearmanr(n_r if cond == "rest" else n_w, sco[(fname, cond)])
                rows.append({"task": tname, "family": fname, "subset": f"spearman_{cond}_windows",
                             "n": len(subs_ok), "note": f"rho={rho:.3f} p={pv:.4f}"})

    pd.DataFrame(subj_rows).to_csv(OUT / "win_subject.tsv", sep="\t", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "win_subset.csv", index=False)
    logger.info("\n" + df[df["subset"].str.startswith(("matched", "all", "walk", "both", "ratio"))]
                .to_string(index=False))


# ---------------------------------------------------------------- ③ ladder ----
def _wfeat_one(args):
    """工作进程：算一名被试一个条件的逐窗 120 维特征并落缓存。

    逐窗特征完全复用 features 的提取函数（不重写），因为阶梯三级必须
    建立在完全相同的特征定义上，否则三级之间不可比。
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
    """先把所有需要的窗级特征缓存备齐（可多进程；不涉 KMeans，不影响线程钉死的可复现性）。"""
    todo = [(s, c, rebuild) for (s, c) in pairs]
    if jobs <= 1:
        return [_wfeat_one(t) for t in todo]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(_wfeat_one, todo, chunksize=1))


def load_wfeat(sub, cond, subj, tol=1e-4):
    """读缓存并自检：跳窗均值必须等于已落盘的被试级特征行。"""
    cache = WF / f"{sub}_{cond}.npz"
    if not cache.exists():
        return None
    W = np.load(str(cache))["W"].astype(float)
    m = W.mean(axis=0)
    if not np.allclose(m, subj, rtol=tol, atol=1e-8):
        bad = int(np.argmax(np.abs(m - subj) / (np.abs(subj) + 1e-12)))
        logger.warning(f"  窗级均值≠被试级特征 {sub}/{cond} 列{bad} "
                       f"{m[bad]:.6g} vs {subj[bad]:.6g}")
    return W


def _fit_fold(Xtr, ytr, Xte):
    sc = RobustScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l2", C=1.0, class_weight="balanced",
                             max_iter=5000, random_state=SEED)
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def part_ladder(rebuild, smoke=0, jobs=1):
    """窗级(泄漏) / 被试级5折 / LOSO 三级：同一批特征、同一分类器、只差划分单位。"""
    tasks_map, sp_r, sp_w, _cols = tasks(smoke)
    fams = {"Spectral120": slice(None), "Spectral30": rel30()}

    pairs = sorted({(s, c) for subs, _ in tasks_map.values()
                    for s in subs for c in ("rest", "walk")})
    logger.info(f"  窗级特征需求 {len(pairs)} 个 (被试,条件)，jobs={jobs}")
    t0 = time.time()
    res = ensure_wfeat(pairs, rebuild, jobs)
    built = sum(1 for r in res if r[2] == "built")
    miss = [r[:2] for r in res if r[2] == "missing"]
    logger.info(f"  窗级特征就绪：新建 {built}，命中缓存 {len(res) - built - len(miss)}，"
                f"缺失 {len(miss)} {miss[:5]}，耗时 {time.time() - t0:.0f}s")

    rows = []
    for tname, (subs, y) in tasks_map.items():
        if len(np.unique(y)) < 2:
            logger.warning(f"  [{tname}] 标签单一类别，跳过")
            continue
        ymap = dict(zip(subs, y))
        for cond, sp in (("rest", sp_r), ("walk", sp_w)):
            per_sub = {}
            for s in subs:
                W = load_wfeat(s, cond, sp[s])
                if W is not None:
                    per_sub[s] = W
            if len(per_sub) < 10:
                logger.warning(f"  [{tname}/{cond}] 可用被试 {len(per_sub)}，跳过")
                continue
            names = list(per_sub)
            sub_y = np.array([ymap[s] for s in names])
            for fname, tag in fams.items():
                # ---- tier W：把窗当独立样本随机五折（同一被试的窗会同时出现在训练与测试侧）----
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

                # ---- tier S5 / LOSO：被试级特征 ----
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
                logger.info(f"  [{tname}/{cond}/{fname}] 三级阶梯完成（n_sub={len(names)}）")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ladder.csv", index=False)
    logger.info("\n" + df.to_string(index=False))


# ------------------------------------------------------------- ④ equalize ----
def part_equalize(smoke=0, draws=20):
    """④ 窗数等量化：不删被试，把两个条件的窗数统一抽到同一个 k 再重算被试级特征。

    ② 的删人法（|n_walk-n_rest|<=5）会一次性剔掉 15 名窗数极端者，而他们的 OOF
    分数是 0.0000/0.9994 这类极端值 —— 也就是说条件效应可能只是极少数不稳定
    特征向量造成的。删人不是回答这个问题的好办法（会把信号和噪声一起删掉），
    因此这里改成直接消除平均深度的差异：每人每个条件都随机抽 k 个窗取均值，
    重复多次看条件差的分布。k 取 ≤ min(n_rest, n_walk) 才是公平的。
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
                    help="只取前 N 名被试（冒烟测试，不作为正式数字）")
    ap.add_argument("--jobs", type=int, default=0,
                    help="窗级特征提取的进程数（0=自动取 CPU 数的一半）")
    a = ap.parse_args()
    parts = [x.strip() for x in a.part.split(",")]
    if a.smoke:
        # 冒烟产物单独存放，绝不覆盖正式数字
        globals()["OUT"] = OUT / f"smoke_n{a.smoke}"
        OUT.mkdir(parents=True, exist_ok=True)
    jobs = a.jobs or max(1, (os.cpu_count() or 2) // 2)
    logger.info("=" * 66)
    logger.info(f"robustness 部件={parts} 置换={a.perm} smoke={a.smoke} jobs={jobs} "
                f"线程钉死={os.environ.get('OMP_NUM_THREADS') == '1'}")
    if "stab" in parts:
        part_stab(a.perm, a.smoke)
    if "win" in parts:
        part_win(a.smoke)
    if "ladder" in parts:
        part_ladder(a.rebuild_wfeat, a.smoke, jobs)
    if "eq" in parts:
        part_equalize(a.smoke)
    logger.info(f"落盘：{OUT}")


if __name__ == "__main__":
    main()
