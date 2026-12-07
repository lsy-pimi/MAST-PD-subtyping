"""
subtype_labels.py — 派生 HC / PIGD / TD 标签并重建被试级折划分

输入:
    03_数据/清洗数据/<ds00007526[_tag]>/participants_clean.tsv   (127 人)

输出:
    同目录/subtype_labels.tsv                    每人一行: group / subtype / 是否可用
    同目录/cv_splits_subtype/<task>/fold_{k}_{train,val,test}.tsv

任务:
    pigd_td    PD 内部 PIGD vs TD 二分类 (标签 0=PIGD, 1=TD)
    three      三分类 HC / PIGD / TD (标签 0=HC, 1=PIGD, 2=TD)

分型标准 (Stebbins 等):
    ratio = td_score / pigd_score 的**倒数** —— 这里用 pigd/td:
        td == 0 且 pigd > 0   -> PIGD (比值 +∞)
        pigd/td >= 1.15       -> PIGD
        pigd/td <= 0.90       -> TD
        0.90 < ratio < 1.15   -> INDET (中间型, 标签本质任意, 剔除)
        两者全 0              -> BOTH0 (极轻症, 无法定向, 剔除)

设计要点:
    * 折划分在被试级, 且**同一被试的所有窗口只落在一个分区** (防泄漏)
    * 三分类里 HC 只有 23 人, 故 val 比例提到 0.25 (少数类太少时 20% 不够)
    * 种子 42, 与二分类 baseline 同种子, 便于对照
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).parent))
from config import CLEAN_DATA_DIR, setup_logger

logger = setup_logger("subtype_labels")

N_FOLDS = 5
SEED = 42
VAL_RATIO = 0.25          # 三分类 HC 少, 比 baseline 的 0.20 更大
VAL_RATIO_BINARY = 0.20   # PIGD vs TD 类别平衡, 沿用 0.20

LABEL_DIR = CLEAN_DATA_DIR / "cv_splits_subtype"


# ============================================================
# 1. 标签派生
# ============================================================
def derive_subtype(df: pd.DataFrame) -> pd.DataFrame:
    """给每个被试打上 subtype 与 usable 标记。"""
    out = []
    for _, r in df.iterrows():
        pid = r["participant_id"]
        group = r["group"]
        p, t = r.get("pigd_score", np.nan), r.get("td_score", np.nan)

        if group == "HC":
            out.append({"participant_id": pid, "group": group,
                        "subtype": "HC", "pigd_score": np.nan,
                        "td_score": np.nan, "ratio": np.nan,
                        "usable": True, "exclude_reason": ""})
            continue

        # PD
        if pd.isna(p) or pd.isna(t):
            out.append({"participant_id": pid, "group": group, "subtype": "NA",
                        "pigd_score": p, "td_score": t, "ratio": np.nan,
                        "usable": False, "exclude_reason": "missing_pigd_td"})
            continue

        if t == 0 and p == 0:
            st, ok, why = "BOTH0", False, "both_zero"
        elif t == 0:
            st, ok, why = "PIGD", True, ""
        else:
            ratio = p / t
            if ratio >= 1.15:
                st, ok, why = "PIGD", True, ""
            elif ratio <= 0.90:
                st, ok, why = "TD", True, ""
            else:
                st, ok, why = "INDET", False, "indeterminate"

        out.append({"participant_id": pid, "group": group, "subtype": st,
                    "pigd_score": p, "td_score": t,
                    "ratio": (np.inf if t == 0 else p / t),
                    "usable": ok, "exclude_reason": why})
    return pd.DataFrame(out)


# ============================================================
# 2. 折划分
# ============================================================
def make_splits(subs, labels, val_ratio, task):
    """五折被试级划分, 每折再从训练被试里留出 val。

    subs:   list[str]
    labels: list[int]
    """
    subs = np.asarray(subs)
    labels = np.asarray(labels)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    for fold, (tr_val_idx, test_idx) in enumerate(skf.split(subs, labels)):
        tr_val_subs, tr_val_labels = subs[tr_val_idx], labels[tr_val_idx]
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio,
                                     random_state=SEED + fold)
        tr_idx, val_idx = next(sss.split(tr_val_subs, tr_val_labels))

        for name, idx in (("train", tr_val_subs[tr_idx]),
                          ("val", tr_val_subs[val_idx]),
                          ("test", subs[test_idx])):
            d = LABEL_DIR / task
            d.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"participant_id": list(idx)}) \
              .to_csv(str(d / f"fold_{fold}_{name}.tsv"), sep="\t", index=False)

        # 记录每折各类别人数
        _, cnt_tr = np.unique(tr_val_labels[tr_idx], return_counts=True)
        _, cnt_val = np.unique(tr_val_labels[val_idx], return_counts=True)
        _, cnt_te = np.unique(labels[test_idx], return_counts=True)
        logger.info(f"  [{task}] Fold {fold}: train{cnt_tr.tolist()} "
                    f"val{cnt_val.tolist()} test{cnt_te.tolist()}")


# ============================================================
# 主流程
# ============================================================
def main():
    logger.info("=" * 60)
    logger.info("subtype_labels")
    logger.info(f"清洗数据目录: {CLEAN_DATA_DIR}")
    logger.info("=" * 60)

    df = pd.read_csv(str(CLEAN_DATA_DIR / "participants_clean.tsv"), sep="\t")
    logger.info(f"清洗后队列: {len(df)} 人")

    lab = derive_subtype(df)
    lab.to_csv(str(CLEAN_DATA_DIR / "subtype_labels.tsv"), sep="\t", index=False)

    logger.info("\n亚型分布:")
    for k, v in lab["subtype"].value_counts().items():
        logger.info(f"  {k}: {v}")

    # --- 任务 1: PD 内部 PIGD vs TD ---
    sub = lab[(lab["subtype"] == "PIGD") | (lab["subtype"] == "TD")]
    y1 = (sub["subtype"] == "TD").astype(int).tolist()   # 0=PIGD, 1=TD
    logger.info(f"\n任务 pigd_td: {len(sub)} 人 "
                f"(PIGD={y1.count(0)}, TD={y1.count(1)})")
    make_splits(sub["participant_id"].tolist(), y1, VAL_RATIO_BINARY, "pigd_td")

    # --- 任务 2: 三分类 HC / PIGD / TD ---
    sub3 = lab[lab["subtype"].isin(["HC", "PIGD", "TD"])]
    mapping = {"HC": 0, "PIGD": 1, "TD": 2}
    y3 = sub3["subtype"].map(mapping).astype(int).tolist()
    logger.info(f"\n任务 three: {len(sub3)} 人 "
                f"(HC={y3.count(0)}, PIGD={y3.count(1)}, TD={y3.count(2)})")
    make_splits(sub3["participant_id"].tolist(), y3, VAL_RATIO, "three")

    # --- 任务 3: 阳性对照 PD vs HC (复用同一队列, 便于对照) ---
    subp = lab[lab["group"].isin(["HC", "PD"])]
    yp = (subp["group"] == "PD").astype(int).tolist()
    logger.info(f"\n任务 pd_hc: {len(subp)} 人 "
                f"(HC={yp.count(0)}, PD={yp.count(1)})")
    make_splits(subp["participant_id"].tolist(), yp, VAL_RATIO_BINARY, "pd_hc")

    logger.info(f"\n标签表: {CLEAN_DATA_DIR / 'subtype_labels.tsv'}")
    logger.info(f"折划分: {LABEL_DIR}")
    logger.info("subtype_labels 完成。")


if __name__ == "__main__":
    main()
