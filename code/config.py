"""
config.py - Shared configuration for the NeuroAtten-PD replication project

Paper: Attention-Guided Rest-Walk EEG Modeling for Parkinson's Disease
      Classification Using CNN Features and Transformer Encoding
Journal: Appl. Sci. 2026, 16, 8376
"""
import os
from pathlib import Path

# ============================================================
# Paths
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ============================================================
# Experiment isolation switch (added 2026-10-07)
# ============================================================
# Background: "baseline" is the full run of 2026-09-11, stored in the unsuffixed folders
#       (data/clean/ds00007526 and results); it must stay intact for A/B comparison.
#
# Rule: folders that are *written* get the RUN_TAG suffix; read-only folders do not.
#   RUN_TAG = "" / "baseline" / "original" -> unsuffixed folders (read/write baseline output)
#   RUN_TAG = "nomuscle"                   -> read/write *_nomuscle folders
#
# Set RUN_TAG to "baseline" to inspect the baseline results;
# keep the current value to run the corrected pipeline. The two never overwrite each other.
RUN_TAG = "nomuscle"


def _isolated(p: Path) -> Path:
    """Append the experiment tag to a folder that is written to."""
    if RUN_TAG in (None, "", "baseline", "original"):
        return p
    return p.with_name(f"{p.name}_{RUN_TAG}")


# --- Read-only (not isolated) ---
RAW_DATA_DIR   = PROJECT_ROOT / "data" / "raw" / "ds00007526"
CODE_DIR       = PROJECT_ROOT / "code"
LOG_DIR        = PROJECT_ROOT / "logs"          # file names carry a time stamp, no isolation needed

# --- Written (isolated) ---
CLEAN_DATA_DIR = _isolated(PROJECT_ROOT / "data" / "clean" / "ds00007526")
RESULT_DIR     = _isolated(PROJECT_ROOT / "results")

CACHE_DIR      = CLEAN_DATA_DIR / "participant_cache"
FEATURES_DIR   = CLEAN_DATA_DIR / "features"
CV_SPLITS_DIR   = CLEAN_DATA_DIR / "cv_splits"
QC_DIR          = CLEAN_DATA_DIR / "qc_report"

MODEL_DIR      = RESULT_DIR / "models"
METRICS_DIR    = RESULT_DIR / "metrics"
FIGURES_DIR    = RESULT_DIR / "figures"
PRED_DIR       = RESULT_DIR / "predictions"
ABLATION_DIR   = RESULT_DIR / "ablation"

for d in [LOG_DIR, RESULT_DIR, CACHE_DIR, FEATURES_DIR, CV_SPLITS_DIR, QC_DIR,
          MODEL_DIR, METRICS_DIR, FIGURES_DIR, PRED_DIR, ABLATION_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================
# Separate configuration for the MultimodalFoG dataset (window-level FOG / non-FOG classification)
# ============================================================
# Design: fully isolated from the PD EEG data; output goes to data/clean/MultimodalFoG and
#       results_nomuscle/MultimodalFoG and never reuses or overwrites PD EEG folders or results.
FOG_RAW_DATA_DIR   = PROJECT_ROOT / "data" / "raw" / "MultimodalFoG"
FOG_CLEAN_DATA_DIR = PROJECT_ROOT / "data" / "clean" / "MultimodalFoG"

FOG_CACHE_DIR    = FOG_CLEAN_DATA_DIR / "participant_cache"
FOG_FEATURES_DIR = FOG_CLEAN_DATA_DIR / "features"
FOG_CV_SPLITS_DIR = FOG_CLEAN_DATA_DIR / "cv_splits"
FOG_QC_DIR       = FOG_CLEAN_DATA_DIR / "qc_report"

FOG_RESULT_DIR  = RESULT_DIR / "MultimodalFoG"
FOG_MODEL_DIR   = FOG_RESULT_DIR / "models"
FOG_METRICS_DIR = FOG_RESULT_DIR / "metrics"
FOG_FIGURES_DIR = FOG_RESULT_DIR / "figures"
FOG_PRED_DIR    = FOG_RESULT_DIR / "predictions"

FOG_TF_DIR      = FOG_CLEAN_DATA_DIR / "timefreq"      # time-frequency image tensors
FOG_CNN_MODEL_DIR = FOG_RESULT_DIR / "cnn_models"      # 2D CNN weights
FOG_CNN_METRICS_DIR = FOG_RESULT_DIR / "cnn_metrics"
FOG_CNN_PRED_DIR = FOG_RESULT_DIR / "cnn_predictions"

FOG_SLIDE_DIR   = FOG_CLEAN_DATA_DIR / "sliding_cache"  # overlapping-window augmentation cache
FOG_SLIDE_RESULT_DIR = FOG_RESULT_DIR / "sliding"        # overlapping-window augmentation results

FOG_PERSUBJ_DIR = FOG_RESULT_DIR / "per_subject"        # within-participant validation results

# ============================================================
# EEG-only experiment (aligned with Self-EEGNet, 2026: 25 EEG channels, no EMG/IMU)
# ============================================================
FOG_EEGONLY_DIR = FOG_RESULT_DIR / "eeg_only"           # EEG-only experiment output
FOG_EEGONLY_MODEL_DIR = FOG_EEGONLY_DIR / "models"
FOG_EEGONLY_METRICS_DIR = FOG_EEGONLY_DIR / "metrics"
FOG_EEGONLY_PRED_DIR = FOG_EEGONLY_DIR / "predictions"

# EEG-specific configuration for Self-EEGNet (2026), see its Sections 2.1 and 2.5
FOG_EEGONLY = {
    "sf_target":        256,          # the paper resamples to 256 Hz
    "window_sec":       3.0,          # 3 s, non-overlapping
    "minmax_range":     (-1.0, 1.0),  # min-max scaling to [-1, 1]
    "n_channels":       25,           # 25-channel EEG
    "samples_256":      768,          # 256 Hz × 3 s
    "mrmr_features":    64,           # 4775 -> 64 features selected by mRMR
    "self_onn_q":       3,            # Self-ONN order q = 3
    "fog_min_sec":      5.0,
    "excluded_patients": ["002", "005"],
    "used_patients": ["001", "003", "004", "006", "007", "008",
                      "009", "010", "011", "012"],
}

# ============================================================
# Window sampling cap (aligned with the published configuration)
# ============================================================
# The 2022/2026 papers use all 33,195 windows; earlier runs of this project capped the
# number of windows per participant at 120 to bound computation. Set to None to **use all windows**
# (same as the published configuration). The value is read uniformly by the training scripts (they
# all refer to train_mod.MAX_WINDOWS_PER_PATIENT), so one change here takes effect everywhere.
FOG_MAX_WINDOWS_PER_PATIENT = None

for d in [FOG_CLEAN_DATA_DIR, FOG_CACHE_DIR, FOG_FEATURES_DIR, FOG_CV_SPLITS_DIR,
          FOG_QC_DIR, FOG_RESULT_DIR, FOG_MODEL_DIR, FOG_METRICS_DIR,
          FOG_FIGURES_DIR, FOG_PRED_DIR, FOG_TF_DIR, FOG_CNN_MODEL_DIR,
          FOG_CNN_METRICS_DIR, FOG_CNN_PRED_DIR, FOG_SLIDE_DIR,
          FOG_SLIDE_RESULT_DIR, FOG_PERSUBJ_DIR, FOG_EEGONLY_DIR,
          FOG_EEGONLY_MODEL_DIR, FOG_EEGONLY_METRICS_DIR,
          FOG_EEGONLY_PRED_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# MultimodalFoG preprocessing parameters (see the MultimodalFoG data requirements note)
FOG_PREPROCESS = {
    "sf_original":   500,      # original sampling rate, Hz
    "sf_target":     250,      # resampling target, Hz (the paper also mentions 256 Hz; measured 500 -> 250)
    "eeg_bandpass":  (0.5, 40.0),
    "eeg_notch":     50.0,     # mains interference
    "emg_bandpass":  (20.0, 200.0),
    "imu_lowpass":   20.0,
    "window_sec":    3.0,      # 3 s non-overlapping windows
    "samples_per_window": 750,  # 250 Hz × 3 s
    "fog_min_sec":   5.0,      # minimum FOG episode duration (>= 5 s)
    "excluded_patients": ["002", "005"],  # FOG segments shorter than 5 s
    "used_patients": ["001", "003", "004", "006", "007", "008",
                      "009", "010", "011", "012"],
    # Column mapping (61 columns, comma separated)
    "eeg_cols": list(range(2, 27)),        # 25 channels
    "emg_cols": [27, 28, 30, 31],          # 4 channels (col 29 = EOG is skipped)
    "imu_cols": [53, 54, 55],              # 3 channels (arm accelerometer)
    "label_col": 60,
}

FOG_EEG_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "Fz", "Cz", "Pz", "FC1", "FC2", "CP1", "CP2",
    "FC5", "FC6", "CP5", "CP6", "TP9", "TP10",
]

# ============================================================
# Time-frequency image (option A: 2D CNN) parameters
# ============================================================
# Design: each window -> STFT spectrogram (C, n_freq, n_time), fed to a CNN as a 2D image.
#       FOG shows visible burst-like motion artefacts in the spectrogram, the mainstream approach for FOG detection.
FOG_TF = {
    "sf":              250,      # sampling rate, Hz (same as the cleaned data)
    "nperseg":         64,       # STFT window length (0.256 s)
    "noverlap":        48,       # overlap (75%)
    "fmax":            40.0,     # upper EEG frequency, Hz
    "n_freq_bins":     32,       # frequency axis downsampled to 32 bins
    "n_time_bins":     32,       # time axis downsampled to 32 bins -> 32 x 32 image
    "log_scale":       True,     # log power (dB)
    "modalities": {              # per-modality parameters
        "EEG": {"fmax": 40.0},
        "EMG": {"fmax": 120.0},
        "IMU": {"fmax": 20.0},
    },
}

# Time-frequency image 2D CNN parameters
FOG_CNN = {
    "in_channels":  25,          # 25 EEG channels (one time-frequency image per channel)
    "img_h":        32,
    "img_w":        32,
    "conv_filters": [32, 64, 128],
    "kernel":       3,
    "dropout":      0.3,
    "latent_dim":   128,
    "n_classes":    1,
}

FOG_CNN_TRAIN = {
    "epochs":      100,
    "batch_size":  64,
    "lr":          3e-4,
    "weight_decay": 1e-4,
    "patience":    15,
    "grad_clip":   1.0,
    "n_ensemble":  3,
}

# ============================================================
# Overlapping-window augmentation parameters
# ============================================================
# Design: 3 s windows with a 0.5 s stride = 83% overlap, about six times as many windows.
#       Overlapping windows are used for the **training set only**; validation and test keep the original
#       non-overlapping windows to avoid evaluation leakage (overlap would inflate test-set similarity).
FOG_SLIDING = {
    "window_sec":    3.0,      # window length (same as baseline)
    "stride_sec":    0.5,      # stride -> 3.0 / 0.5 = 6x windows
    "window_samples": 750,     # 3.0s @250Hz
    "stride_samples": 125,     # 0.5s @250Hz
    "apply_to":      "train",  # training set only ('train' | 'all')
}

# ============================================================
# Preprocessing parameters (Table 2 of the paper)
# ============================================================
PREPROCESS = {
    "sf_original":    250,       # original sampling rate, Hz
    "sf_target":      128,       # resampling target, Hz
    "notch_freq":     50,        # notch frequency, Hz
    "bandpass_low":   0.5,       # band-pass lower cut-off, Hz
    "bandpass_high":  40.0,      # band-pass upper cut-off, Hz
    "reference":      "average", # re-referencing
    "ica_explained_variance": 0.99,
    "ica_max_iter":          800,
    "ica_tol":              0.001,
    "ica_n_components":       15,     # maximum number of ICA components
    "ica_method":           "fastica", # ICA algorithm
    "ica_eog_threshold":     3.0,     # z-score threshold of find_bads_eog
    # Disabled on 2026-10-07. MNE's find_bads_muscle relies on high-frequency power, but the data
    # are already low-passed at 0.5-40 Hz and resampled to 128 Hz, so its premise does not hold: it
    # flags 5-15 of the 15 components in a single record. Combined with the truncation
    # "sorted(exclude)[:max_exclude]" in preprocess.py, which cuts by **component index**, the removed
    # components were the highest-variance FastICA components (176/266 records hit the cap of 3).
    # Section 2.2 of the manuscript mentions only eye components and "statistically extreme sources".
    "ica_use_muscle":        False,   # detect muscle components with find_bads_muscle
    "ica_max_exclude_frac":  0.20,    # maximum fraction of components removed per record (conservative)
    "window_sec":     6.0,       # window length, s
    "step_sec":       3.0,       # step, s
    "samples_per_window": 768,   # 128 Hz × 6 s
    "rest_peak_thresh_uv":  500,   # peak-amplitude threshold, rest, uV
    "walk_peak_thresh_uv": 1200,  # peak-amplitude threshold, walking, uV
    "adaptive_cap_uv":      2500,  # adaptive recovery cap, uV
    "target_channel_ratio": 0.90,  # usability threshold for the target montage
    "target_n_channels":    60,    # number of target channels (must match the model input)
}

# ============================================================
# Cross-validation parameters
# ============================================================
CV = {
    "n_folds":       5,
    "random_seed":   42,
    "val_ratio":     0.20,  # validation share of train + validation
    "threshold_grid": [round(0.05 + 0.01 * i, 2) for i in range(91)],  # 0.05–0.95
    "min_specificity": 0.50,

    # --- Global threshold search criterion ---
    # space: "logit" | "prob"
    #   "logit": search in the de-saturated space. When the sigmoid saturates (e.g. 75% of the
    #            participants score above 0.999), candidates in the probability domain are
    #            indistinguishable and the threshold is pushed into a gap at the right end (th = 0.994 / Spe = 1.0 / Sen = 0.52).
    # criterion: "gmean" | "ba" | "youden" | "f1" | "fbeta"
    #   "gmean" = sqrt(Se * Sp): default. Under strong imbalance (HC = 23 / PD = 106) the degenerate and
    #            the usable solution can share the same BA (both gave BA = 0.759 in one run,
    #            but Se/Sp moved from 0.52/1.00 to 0.74/0.78); gmean excludes the degenerate one.
    #   "ba"   : previous criterion, kept for comparison (written to the *_legacy column).
    "threshold_space":     "logit",
    "threshold_criterion": "gmean",
    "threshold_fbeta":     1.0,
}

# ============================================================
# Training parameters
# ============================================================
TRAIN = {
    "epochs":            100,
    "batch_size":        64,
    "lr":                1e-4,
    "weight_decay":      3e-4,
    "pos_weight":        1.0,  # the dynamic value n_hc/n_pd is used in practice; this is a fallback
    "max_windows_per_participant": 60,
    "n_ensemble":        3,
    "patience":          15,     # early stopping
    "grad_clip":         1.0,
    "dropout_conv":      0.25,
    "dropout_transformer": 0.10,
    "dropout_cls":       0.30,
    "verbose":           True,
    "print_every":       5,      # print every N batches
}

# ============================================================
# NeuroAtten-PD model parameters
# ============================================================
NEUROATTEN = {
    "n_channels":     60,
    "n_samples":      768,
    "conv_filters":   [32, 64, 128],
    "conv_kernels":   [7, 5, 3],
    "conv_pool":      [4, 4, 4],
    "latent_dim":     128,       # d
    "se_reduction":   8,         # SE reduction ratio
    "n_heads":        4,
    "n_transformer_layers": 2,
    "ffn_dim":        256,
    "n_classes":      1,        # binary classification (sigmoid)
}

# ============================================================
# Baseline deep-learning model parameters
# ============================================================
DL_BASELINES = {
    "n_channels":  60,
    "n_samples":   768,
    "n_classes":   1,
}

# ============================================================
# Baseline machine-learning models
# ============================================================
ML_MODELS = [
    "LogReg",
    "LinearSVM",
    "RBF-SVM",
    "RandomForest",
    "ExtraTrees",
    "HistGB",
]

# ============================================================
# Device
# ============================================================
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# Logging utilities
# ============================================================
import logging
from datetime import datetime

def setup_logger(name: str, log_dir: Path = LOG_DIR) -> logging.Logger:
    """Create a separate logger for each script."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{name}_{ts}.log"
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(str(log_file), encoding="utf-8")
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.info(f"Log file: {log_file}")
    logger.info(f"Device: {DEVICE}")
    return logger
