"""
features.py - Feature extraction and cross-validation splits

Input:
    data/clean/ds00007526/participant_cache/   # cache written by preprocess.py
    data/clean/ds00007526/participants_clean.tsv
    data/clean/ds00007526/target_montage.tsv

Output:
    data/clean/ds00007526/cv_splits/            # five-fold cross-validation partitions
        ├── fold_0_train.tsv
        ├── fold_0_val.tsv
        ├── fold_0_test.tsv
        └── ... (fold_1 ~ fold_4)
    data/clean/ds00007526/features/            # participant-level engineered features
        ├── features_rest.tsv
        ├── features_walk.tsv
        └── features_diff.tsv

Log:
    logs/features_<timestamp>.log

Pipeline (Section 2.3 and 2.5 of the manuscript):
    1. Load the participant cache and the target montage
    2. Align all participants to the 60-channel target montage
    3. Five-fold stratified participant-level cross-validation (seed 42, validation = 20%)
    4. Feature extraction (input to the ML models):
       a. Spectral features (delta/theta/alpha/beta/gamma, absolute + relative power, theta/beta ratio, alpha/beta ratio)
       b. Aperiodic spectral descriptors (PSD slope, offset)
       c. Time-domain features (mean absolute amplitude, standard deviation, peak-to-peak, line length)
       d. Nonlinear complexity (permutation entropy, Lempel-Ziv complexity)
       e. Spatial summaries (global + frontal/central/parietal/temporal/occipital regions)
       f. Three views: rest, walk, diff (walk - rest)
    5. Participant-level aggregation (mean across windows)
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    CLEAN_DATA_DIR, CACHE_DIR, FEATURES_DIR, CV_SPLITS_DIR,
    PREPROCESS, CV, setup_logger,
)

logger = setup_logger("features")


# ============================================================
# Region definitions (international 10-20 system)
# ============================================================
REGION_MAP = {
    "frontal":   ["Fp1","Fp2","F3","F4","Fz","F5","F6","F7","F8","F9","F10",
                  "AF3","AF4","AFz","F1","F2"],
    "central":   ["Cz","C1","C2","C3","C4","C5","C6",
                  "FC1","FC2","FC3","FC4","FC5","FC6","FCz"],
    "parietal":  ["Pz","P1","P2","P3","P4","P5","P6","P7","P8","P9","P10",
                  "CP1","CP2","CP5","CP6"],
    "temporal":  ["T7","T8","T9","T10","FT7","FT8","TP7","TP8","TP9","TP10"],
    "occipital": ["O1","O2","Oz","PO3","PO4","POz"],
}

# Frequency-band definitions (Hz)
BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
    "gamma": (30, 40),
}


# ============================================================
# Loading the participant cache
# ============================================================
def load_participant_cache(sub_id: str, target_chs: list[str]) -> dict | None:
    """Load the preprocessed cache of one participant and align it to the target montage."""
    cache_dir = CACHE_DIR / sub_id
    meta_path = cache_dir / f"{sub_id}_meta.json"
    if not meta_path.exists():
        return None

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    result = {"meta": meta}
    for cond in ["rest", "walk"]:
        npz_path = cache_dir / f"{sub_id}_{cond}.npz"
        if not npz_path.exists():
            return None
        data = np.load(str(npz_path))["data"]  # (n_win, n_ch, n_samp)
        # Align to the target montage
        ch_map = {ch: i for i, ch in enumerate(meta["channels"])}
        n_win, _, n_samp = data.shape
        aligned = np.zeros((n_win, len(target_chs), n_samp), dtype=data.dtype)
        for j, tch in enumerate(target_chs):
            if tch in ch_map:
                aligned[:, j, :] = data[:, ch_map[tch], :]
        result[cond] = aligned

    return result


# ============================================================
# Feature-extraction functions
# ============================================================
def to_microvolt(data: np.ndarray) -> np.ndarray:
    """Convert EEG amplitude from volts (V) to microvolts (uV).

    Fix P0 (the root-cause remedy for the collapse of the ML baseline):
    The cached data are in volts (measured mean |x| ~ 7e-6, i.e. 7 uV). Estimating the PSD
    with Welch directly on V puts the absolute power at ~ 1e-11 V^2, which causes three problems:
        1. The cross-participant scale of the absolute-power columns is tiny (~ 1e-12); RobustScaler
           amplifies them by 1e11-1e12, they dominate the L2 penalty and suppress the discriminative columns (the main cause of the ML collapse);
        2. They are of the same order as the 1e-10 guard in the denominator of the relative power, which distorts rel_* features;
        3. The magnitude of the time-domain features (physically readable in uV) is not intuitive.
    After the conversion to uV the absolute power is ~ 1e-1 uV^2 and these problems disappear.
    """
    return np.asarray(data, dtype=np.float64) * 1e6



def extract_spectral_features(data: np.ndarray, sf: int) -> np.ndarray:
    """
    Spectral features: absolute/relative power per band + theta/beta ratio + alpha/beta ratio.
    data: (n_ch, n_samp), a single window; **the unit must be uV** (see to_microvolt)
    Returns: (n_ch, n_features)
    """
    from scipy.signal import welch
    n_ch, n_samp = data.shape
    feats = []

    for ch in range(n_ch):
        freqs, psd = welch(data[ch], fs=sf, nperseg=min(256, n_samp))
        band_powers = {}
        # Fix P0: the guard term is lowered from 1e-10 to 1e-12.
        # The former 1e-10 was of the same order as the true band power in uV^2 and distorted the denominator
        # of the relative power (with the old data in V the true power was only ~ 1e-11, raised more than tenfold
        #  by the + 1e-10 term, so rel_* was systematically compressed). With uV the true power is ~ 1e-1 and 1e-12 only guards against division by zero.
        total_power = np.sum(psd[(freqs >= 0.5) & (freqs <= 40)]) + 1e-12

        for band, (flo, fhi) in BANDS.items():
            mask = (freqs >= flo) & (freqs < fhi)
            bp = np.sum(psd[mask])
            band_powers[band] = bp

        # Absolute power (uV^2)
        abs_feats = [band_powers[b] for b in BANDS]
        # Relative power
        rel_feats = [band_powers[b] / total_power for b in BANDS]
        # Spectral ratios
        tb_ratio = band_powers["theta"] / (band_powers["beta"] + 1e-12)
        ab_ratio = band_powers["alpha"] / (band_powers["beta"] + 1e-12)

        feats.append(abs_feats + rel_feats + [tb_ratio, ab_ratio])

    return np.array(feats)  # (n_ch, 12)


def extract_aperiodic_features(data: np.ndarray, sf: int) -> np.ndarray:
    """Aperiodic features: PSD slope + offset (linear fit in log-log coordinates)."""
    from scipy.signal import welch
    n_ch, n_samp = data.shape
    feats = []

    for ch in range(n_ch):
        freqs, psd = welch(data[ch], fs=sf, nperseg=min(256, n_samp))
        mask = (freqs >= 1) & (freqs <= 40) & (psd > 0)
        if np.sum(mask) > 2:
            log_f = np.log10(freqs[mask])
            log_p = np.log10(psd[mask])
            slope, intercept = np.polyfit(log_f, log_p, 1)
        else:
            slope, intercept = 0, 0
        feats.append([slope, intercept])

    return np.array(feats)  # (n_ch, 2)


def extract_time_features(data: np.ndarray) -> np.ndarray:
    """Time-domain features: mean absolute amplitude, standard deviation, peak-to-peak, line length."""
    n_ch = data.shape[0]
    feats = []
    for ch in range(n_ch):
        sig = data[ch]
        maa = np.mean(np.abs(sig))
        std = np.std(sig)
        ptp = np.ptp(sig)
        ll = np.sum(np.abs(np.diff(sig)))
        feats.append([maa, std, ptp, ll])
    return np.array(feats)  # (n_ch, 4)


def extract_complexity_features(data: np.ndarray) -> np.ndarray:
    """Nonlinear complexity: permutation entropy + Lempel-Ziv complexity."""
    n_ch, n_samp = data.shape
    feats = []

    for ch in range(n_ch):
        sig = data[ch]
        # Permutation entropy (order = 3, delay = 1)
        pe = _permutation_entropy(sig, order=3, delay=1, normalize=True)
        # Lempel-Ziv complexity (binarised signal)
        lz = _lempel_ziv_complexity(sig)
        feats.append([pe, lz])
    return np.array(feats)  # (n_ch, 2)


def _permutation_entropy(sig, order=3, delay=1, normalize=True):
    """Permutation entropy."""
    from math import factorial
    n = len(sig)
    if n < order * delay:
        return 0.0
    patterns = []
    for i in range(n - order * delay + 1):
        idx = [i + j * delay for j in range(order)]
        vals = sig[idx]
        rank = np.argsort(vals)
        patterns.append(tuple(rank))
    from collections import Counter
    c = Counter(patterns)
    total = len(patterns)
    pe = 0.0
    for p in c.values():
        p_i = p / total
        pe -= p_i * np.log2(p_i) if p_i > 0 else 0
    if normalize:
        pe /= np.log2(factorial(order))
    return pe


def _lempel_ziv_complexity(sig):
    """Lempel-Ziv complexity of a binarised signal (LZ76)."""
    binary = (sig > np.median(sig)).astype(int)
    s = "".join(binary.astype(str))
    n = len(s)
    if n == 0:
        return 0.0

    # Count the number of new substrings (an implementation equivalent to the classic LZ76, with bounds protection)
    sub_strings = set()
    ind = 0
    inc = 1
    while True:
        if ind + inc > n:
            break
        sub_str = s[ind:ind + inc]
        if sub_str in sub_strings:
            inc += 1
        else:
            sub_strings.add(sub_str)
            ind += inc
            inc = 1
    c = len(sub_strings)

    # Normalisation
    import math
    return c * math.log2(n) / n if n > 1 else 0.0


def extract_spatial_summary(channel_feats: np.ndarray, ch_names: list[str]) -> np.ndarray:
    """
    Aggregate channel-level features into a global summary and 5 regional summaries.
    channel_feats: (n_ch, n_feat_per_ch)
    Returns: (n_feat_per_ch * 6,), the global mean plus 5 regional means
    """
    n_feat = channel_feats.shape[1]
    summaries = []

    # Global mean
    summaries.append(np.mean(channel_feats, axis=0))  # (n_feat,)

    # Regional means
    for region_name in ["frontal", "central", "parietal", "temporal", "occipital"]:
        region_chs = REGION_MAP.get(region_name, [])
        idx = [i for i, ch in enumerate(ch_names) if ch in region_chs]
        if idx:
            summaries.append(np.mean(channel_feats[idx], axis=0))
        else:
            summaries.append(np.zeros(n_feat))

    return np.concatenate(summaries)  # (n_feat * 6,)


def extract_all_features(windows: np.ndarray, ch_names: list[str], sf: int) -> np.ndarray:
    """
    Extract the full feature set for every window of one participant, then aggregate to participant level.
    windows: (n_win, n_ch, n_samp)
    Returns: participant-level feature vector (1D)
    """
    all_window_feats = []
    for w in range(windows.shape[0]):
        data = windows[w]  # (n_ch, n_samp)

        spec = extract_spectral_features(data, sf)       # (n_ch, 12)
        aperiodic = extract_aperiodic_features(data, sf)  # (n_ch, 2)
        time_f = extract_time_features(data)              # (n_ch, 4)
        complexity = extract_complexity_features(data)    # (n_ch, 2)

        # Channel-level concatenation
        ch_feats = np.concatenate([spec, aperiodic, time_f, complexity], axis=1)  # (n_ch, 20)
        # Spatial summaries (global + 5 regions) -> (20 * 6 = 120,)
        spatial = extract_spatial_summary(ch_feats, ch_names)
        all_window_feats.append(spatial)

    # Participant-level aggregation: mean across windows
    return np.mean(all_window_feats, axis=0)  # (120,)


# ============================================================
# Cross-validation splits
# ============================================================
def create_cv_splits(df_participants: pd.DataFrame):
    """
    Five-fold stratified participant-level cross-validation (seed 42).
    Each fold: ~ 20% test participants; ~ 20% of the remainder is the validation set.
    """
    from sklearn.model_selection import StratifiedKFold
    labels = (df_participants["group"] == "PD").astype(int).values
    sub_ids = df_participants["participant_id"].values

    skf = StratifiedKFold(n_splits=CV["n_folds"], shuffle=True,
                          random_state=CV["random_seed"])

    fold_info = []
    for fold, (train_val_idx, test_idx) in enumerate(skf.split(sub_ids, labels)):
        train_val_subs = sub_ids[train_val_idx]
        train_val_labels = labels[train_val_idx]

        # Split off the internal validation set (20%)
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, test_size=CV["val_ratio"],
                                     random_state=CV["random_seed"] + fold)
        train_idx_inner, val_idx_inner = next(sss.split(train_val_subs, train_val_labels))

        train_subs = train_val_subs[train_idx_inner]
        val_subs = train_val_subs[val_idx_inner]
        test_subs = sub_ids[test_idx]

        # Save the partitions
        pd.DataFrame({"participant_id": train_subs}).to_csv(
            str(CV_SPLITS_DIR / f"fold_{fold}_train.tsv"), sep="\t", index=False)
        pd.DataFrame({"participant_id": val_subs}).to_csv(
            str(CV_SPLITS_DIR / f"fold_{fold}_val.tsv"), sep="\t", index=False)
        pd.DataFrame({"participant_id": test_subs}).to_csv(
            str(CV_SPLITS_DIR / f"fold_{fold}_test.tsv"), sep="\t", index=False)

        fold_info.append({
            "fold": fold,
            "n_train": len(train_subs),
            "n_val": len(val_subs),
            "n_test": len(test_subs),
        })
        logger.info(f"Fold {fold}: train={len(train_subs)}, val={len(val_subs)}, test={len(test_subs)}")

    return fold_info


# ============================================================
# Main pipeline
# ============================================================
def main():
    logger.info("=" * 60)
    logger.info("features - feature extraction and cross-validation splits")
    logger.info("=" * 60)

    # Load the participant table and the target montage
    df_clean = pd.read_csv(str(CLEAN_DATA_DIR / "participants_clean.tsv"), sep="\t")
    target_df = pd.read_csv(str(CLEAN_DATA_DIR / "target_montage.tsv"), sep="\t")
    target_chs = target_df["channel"].tolist()
    logger.info(f"Participants: {len(df_clean)}, target channels: {len(target_chs)}")

    # Create the cross-validation partitions
    logger.info("\n--- Creating five-fold cross-validation partitions ---")
    fold_info = create_cv_splits(df_clean)

    # Feature extraction
    logger.info("\n--- Participant-level feature extraction ---")
    sf = PREPROCESS["sf_target"]
    feat_rest_all = []
    feat_walk_all = []
    feat_diff_all = []
    sub_ids_ok = []

    for idx, row in df_clean.iterrows():
        sub_id = row["participant_id"]
        if idx % 20 == 0:
            logger.info(f"  Feature extraction: {idx}/{len(df_clean)}")

        cache = load_participant_cache(sub_id, target_chs)
        if cache is None:
            logger.warning(f"  {sub_id}: cache missing, skipped")
            continue

        # Convert to uV (P0, see the docstring of to_microvolt)
        rest_wins = to_microvolt(cache["rest"])   # (n_win, n_ch, n_samp)
        walk_wins = to_microvolt(cache["walk"])

        # Extract the three views
        f_rest = extract_all_features(rest_wins, target_chs, sf)
        f_walk = extract_all_features(walk_wins, target_chs, sf)
        f_diff = f_walk - f_rest

        feat_rest_all.append(f_rest)
        feat_walk_all.append(f_walk)
        feat_diff_all.append(f_diff)
        sub_ids_ok.append(sub_id)

    # Save the feature matrices
    feat_rest_df = pd.DataFrame(np.array(feat_rest_all))
    feat_rest_df.insert(0, "participant_id", sub_ids_ok)
    feat_rest_df.to_csv(str(FEATURES_DIR / "features_rest.tsv"), sep="\t", index=False)

    feat_walk_df = pd.DataFrame(np.array(feat_walk_all))
    feat_walk_df.insert(0, "participant_id", sub_ids_ok)
    feat_walk_df.to_csv(str(FEATURES_DIR / "features_walk.tsv"), sep="\t", index=False)

    feat_diff_df = pd.DataFrame(np.array(feat_diff_all))
    feat_diff_df.insert(0, "participant_id", sub_ids_ok)
    feat_diff_df.to_csv(str(FEATURES_DIR / "features_diff.tsv"), sep="\t", index=False)

    logger.info(f"Feature matrices: rest {feat_rest_df.shape}, walk {feat_walk_df.shape}, "
                f"diff {feat_diff_df.shape}")
    logger.info(f"Features saved to {FEATURES_DIR}")
    logger.info("features finished.")


if __name__ == "__main__":
    main()
