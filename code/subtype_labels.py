"""
subtype_labels.py - Derive HC / PIGD / TD labels and rebuild the participant-level fold assignments

Input:
    data/clean/ds00007526[_tag]/participants_clean.tsv   (127 participants)

Output:
    same folder/subtype_labels.tsv                    one row per participant: group / subtype / usable
    same folder/cv_splits_subtype/<task>/fold_{k}_{train,val,test}.tsv

Tasks:
    pigd_td    PIGD vs TD within PD (labels 0 = PIGD, 1 = TD)
    three      three-class HC / PIGD / TD (labels 0 = HC, 1 = PIGD, 2 = TD)

Subtyping rule (Stebbins et al.):
    ratio = td_score / pigd_score; here the reciprocal pigd / td is used:
        td == 0 and pigd > 0   -> PIGD (ratio +inf)
        pigd/td >= 1.15       -> PIGD
        pigd/td <= 0.90       -> TD
        0.90 < ratio < 1.15   -> INDET (intermediate; the label is essentially arbitrary, excluded)
        both zero              -> BOTH0 (very mild disease, no direction, excluded)

Design notes:
    * Folds are assigned at the participant level and **all windows of one participant fall into a single partition** (prevents leakage)
    * There are only 23 HC participants, so the validation share is raised to 0.25 for the three-class task (20% is too small for a rare class)
    * Seed 42, the same as the binary baseline, for comparability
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
VAL_RATIO = 0.25          # few HC in the three-class task; larger than the 0.20 of the baseline
VAL_RATIO_BINARY = 0.20   # PIGD vs TD is class-balanced; 0.20 is kept

LABEL_DIR = CLEAN_DATA_DIR / "cv_splits_subtype"


# ============================================================
# 1. Label derivation
# ============================================================
def derive_subtype(df: pd.DataFrame) -> pd.DataFrame:
    """Assign a subtype and a usable flag to each participant."""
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
# 2. Fold assignment
# ============================================================
def make_splits(subs, labels, val_ratio, task):
    """Five-fold participant-level assignment; each fold also holds out a validation set from the training participants.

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

        # Record the class counts of each fold
        _, cnt_tr = np.unique(tr_val_labels[tr_idx], return_counts=True)
        _, cnt_val = np.unique(tr_val_labels[val_idx], return_counts=True)
        _, cnt_te = np.unique(labels[test_idx], return_counts=True)
        logger.info(f"  [{task}] Fold {fold}: train{cnt_tr.tolist()} "
                    f"val{cnt_val.tolist()} test{cnt_te.tolist()}")


# ============================================================
# Main pipeline
# ============================================================
def main():
    logger.info("=" * 60)
    logger.info("subtype_labels")
    logger.info(f"Cleaned data folder: {CLEAN_DATA_DIR}")
    logger.info("=" * 60)

    df = pd.read_csv(str(CLEAN_DATA_DIR / "participants_clean.tsv"), sep="\t")
    logger.info(f"Cohort after cleaning: {len(df)} participants")

    lab = derive_subtype(df)
    lab.to_csv(str(CLEAN_DATA_DIR / "subtype_labels.tsv"), sep="\t", index=False)

    logger.info("\nSubtype distribution:")
    for k, v in lab["subtype"].value_counts().items():
        logger.info(f"  {k}: {v}")

    # --- Task 1: PIGD vs TD within PD ---
    sub = lab[(lab["subtype"] == "PIGD") | (lab["subtype"] == "TD")]
    y1 = (sub["subtype"] == "TD").astype(int).tolist()   # 0=PIGD, 1=TD
    logger.info(f"\nTask pigd_td: {len(sub)} participants "
                f"(PIGD={y1.count(0)}, TD={y1.count(1)})")
    make_splits(sub["participant_id"].tolist(), y1, VAL_RATIO_BINARY, "pigd_td")

    # --- Task 2: three-class HC / PIGD / TD ---
    sub3 = lab[lab["subtype"].isin(["HC", "PIGD", "TD"])]
    mapping = {"HC": 0, "PIGD": 1, "TD": 2}
    y3 = sub3["subtype"].map(mapping).astype(int).tolist()
    logger.info(f"\nTask three: {len(sub3)} participants "
                f"(HC={y3.count(0)}, PIGD={y3.count(1)}, TD={y3.count(2)})")
    make_splits(sub3["participant_id"].tolist(), y3, VAL_RATIO, "three")

    # --- Task 3: positive control PD vs HC (same cohort, for comparability) ---
    subp = lab[lab["group"].isin(["HC", "PD"])]
    yp = (subp["group"] == "PD").astype(int).tolist()
    logger.info(f"\nTask pd_hc: {len(subp)} participants "
                f"(HC={yp.count(0)}, PD={yp.count(1)})")
    make_splits(subp["participant_id"].tolist(), yp, VAL_RATIO_BINARY, "pd_hc")

    logger.info(f"\nLabel table: {CLEAN_DATA_DIR / 'subtype_labels.tsv'}")
    logger.info(f"Fold assignments: {LABEL_DIR}")
    logger.info("subtype_labels finished.")


if __name__ == "__main__":
    main()
