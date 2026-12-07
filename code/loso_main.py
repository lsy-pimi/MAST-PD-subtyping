# -*- coding: utf-8 -*-
"""
loso_main.py — 主协议（LOSO + balanced-LR）下的全特征族对照 + HC vs PD 任务

背景：被拒稿的全部主张建立在 ExtraTrees 分层 5 折口径上，而正文改用的主协议是
被试级留一（LOSO）+ L2-LogisticRegression(balanced, C=1.0)。本脚本在**同一套
LOSO 协议**下补齐此前只有 ET 口径的特征族，使主表内部完全自洽：

  任务 A（亚型 PIGD vs TD, n=87）
    Spectral120 / Spectral30 / MAST-15(K*band*15区) / **微状态动态11维** / **临床变量**
    + 概率集成 Ens30，配对 DeLong + 2000 分层 bootstrap，非劣界 -0.05
  任务 B（HC vs PD, n=127）
    rest / walk / rest⊕walk 特征级融合 / walk−rest 差分，同上统计
    —— 回答「运动态是否优于静息态」以及「融合是否有增量」这两个阳性问题

防泄漏与 loso_lib.py 完全一致：模板只在训练被试的 GFP 峰值地形图上学习，
被试级留一，RobustScaler 在训练折拟合，分类器超参先验固定（seed 42）。
MAST 的代码路径复用 loso_lib.fast_mast（同一窗口循环内顺带算动态特征），
经 _diag_mast_diff.py 验证：同一模板矩阵下两者 MAST 向量逐位相同。

可复现性（重要）：m31.learn_templates 走 sklearn KMeans，多线程 BLAS 下同一输入
两次调用可得 1e-8 量级差异，经 LOSO 逐级放大后 AUC 会在第三位小数漂移
（rest MAST15：0.6025 多线程 vs 0.6052 多线程重跑）。故本脚本默认把 intra-op
线程数钉为 1（R3_PIN_THREADS=1），正式投稿数字只认单线程固定运行的那一次；
如需关闭钉死，设 R3_PIN_THREADS=0 并在记录中注明。

输出（不覆盖 loso_lib）：06_结果_nomuscle/loso_main/
  oof_sub_{cond}.csv      任务 A 每人 OOF 概率（各特征族一列）
  oof_hcpd_{view}.csv     任务 B 每人 OOF 概率
  subtype_summary.csv     任务 A 主表（AUC/CI/Δ/DeLong/NI）
  hcpd_summary.csv        任务 B 主表
  subgroup_walk.csv       UPDRS-III 分层 / 性别 / 年龄 / LEDD 的 AUC（LOSO 口径）
用法：
    python loso_main.py              # 全部
    python loso_main.py --task sub   # 只跑任务 A
    python loso_main.py --task hcpd  # 只跑任务 B
"""
import os

# 必须在 import numpy 之前设置，否则 BLAS 已按多线程加载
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

# sklearn 1.8 对 penalty='l2' 弃用告警 + 高维小样本收敛告警会刷屏，且不影响数值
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
logger.info(f"intra-op 线程钉死={PINNED} "
            f"(OMP={os.environ.get('OMP_NUM_THREADS')}, "
            f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS')}, "
            f"MKL={os.environ.get('MKL_NUM_THREADS')})")

# 临床变量（任务 A 的临床基线；缺失值以中位数填补）
CLIN_COLS = ["age", "sex", "disease_duration", "ledd", "moca",
             "updrs_part_iii", "updrs_total", "ctt"]


# ---------------------------------------------------------------- 特征 ----------
def dyn11_from_labels(labs, K, sf=SF):
    """单窗标签序列 -> [dwell(K), occupancy(K), self-transition(K)]，调用方再截 11 维。

    与正文 §2.4.2 一致：不做最小时长合并；无出现的簇 dwell/occurrence 记 0。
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
    """一次窗口循环同时产出 MAST(K*band*region) 与微状态动态（11 维取法见调用处）。

    MAST 部分与 loso_lib.fast_mast 逐行等价，保证与已落盘的 loso_summary 可比。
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
    # 跨窗平均（与 28_ 微状态 2x2 的 subject_features 口径一致）
    dyn = np.concatenate([dwell.mean(axis=0),
                          occ.mean(axis=0)[1:],          # 去一维避免完全共线
                          self_tr.mean(axis=0)])         # 4 维自转移
    return out.reshape(-1), dyn.astype(float)


def load_sub_labels():
    """PIGD=0, TD=1（与正文/旧稿一致）；HC 不入亚型任务。"""
    return m31.load_labels()


def load_hcpd_labels():
    par = pd.read_csv(CLEAN_DATA_DIR / "participants_clean.tsv", sep="\t")
    return {r.participant_id: (1 if r.group == "PD" else 0) for r in par.itertuples()}


def clinical_matrix(pids):
    par = pd.read_csv(CLEAN_DATA_DIR / "participants_clean.tsv", sep="\t") \
        .set_index("participant_id")
    X = par.loc[[p for p in pids], CLIN_COLS].copy()
    # sex 在原始表里是 'M'/'F' 字符串，先编码再转数值
    if "sex" in X.columns:
        X["sex"] = X["sex"].map({"M": 1, "F": 0}).fillna(X["sex"])
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    return X.values.astype(float)


def fit_predict_lr(Xtr, Xte, ytr, seed=SEED):
    """LOSO 单折：训练折拟合 RobustScaler + L2-LR，返回测试被试的 positive 概率。"""
    sc = RobustScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l2", C=1.0, class_weight="balanced",
                             max_iter=5000, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    pr = clf.predict_proba(sc.transform(Xte))
    return float(pr[0, list(clf.classes_).index(1)])


# ---------------------------------------------------------------- 统计 ----------
def auc_ci(y, s, b=B):
    """AUC 的 2000 次分层 percentile bootstrap CI。"""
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
    """s_new vs s_ref 的配对 DeLong + bootstrap ΔAUC + 非劣判定。"""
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


# ---------------------------------------------------------------- 任务 A ----------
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
    logger.info(f"[任务A] PIGD vs TD  LOSO n={n}  (PIGD={int((yv == 0).sum())}, TD={int((yv == 1).sum())})")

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

        # 与最强谱基线的配对比较（非劣检验）
        for ref in ("Spectral30", "Spectral120"):
            for tgt in ("MAST15", "MicroDyn11", "Ens30_MAST"):
                if tgt == ref:
                    continue
                rec = {"task": "PIGD_vs_TD", "condition": cond, "family": tgt}
                rec.update(paired(yv, fams[tgt], fams[ref], f"{tgt} vs {ref}"))
                rows.append(rec)

    # 临床基线与 EEG⊕临床（同一 LOSO-LR，被试级特征，与条件无关）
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

    # rest vs walk 条件效应（同被试配对）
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


# ---------------------------------------------------------------- 任务 B ----------
def run_hcpd(smoke=0):
    """HC vs PD：rest / walk / rest⊕walk / walk−rest 差分，同一 LOSO-LR 协议。"""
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
    logger.info(f"[任务B] HC vs PD  LOSO n={n}  (PD={int((yv == 1).sum())}, HC={int((yv == 0).sum())})")

    views = {"S120_rest": ("rest", "s120"), "S30_rest": ("rest", "s30"),
             "S120_walk": ("walk", "s120"), "S30_walk": ("walk", "s30"),
             "S30_concat": ("concat", "s30"), "S120_concat": ("concat", "s120"),
             "S30_diff": ("diff", "s30"), "S120_diff": ("diff", "s120")}
    store = {k: np.full(n, np.nan) for k in views}

    # ---- 静息/行走单条件（MAST/动态需要折内模板） ----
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

    # ---- 特征级融合（rest⊕walk）与差分视图：无需模板，纯被试级 ----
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

    # 关键配对：walk vs rest（同被试）、concat vs walk、concat vs rest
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


# ---------------------------------------------------------------- 分层 ----------
def run_subgroups():
    """UPDRS-III / 性别 / 年龄 / LEDD 分层 AUC（LOSO OOF，描述性，不重训模型）。"""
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
                    help="只取前 N 名被试，用于快速自检（结果不可用于正文）")
    args = ap.parse_args()
    if args.task in ("sub", "all"):
        run_subtype(smoke=args.smoke)
    if args.task in ("hcpd", "all"):
        run_hcpd(smoke=args.smoke)
    if args.task in ("sub", "all") and not args.smoke:
        run_subgroups()


if __name__ == "__main__":
    main()
