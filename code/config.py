"""Shared paths, preprocessing parameters and logging for the analysis scripts."""
import logging
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths. Everything is resolved relative to the repository root, so that the
# code runs unchanged after cloning.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "ds00007526"        # public dataset, read-only
LOG_DIR      = PROJECT_ROOT / "logs"

# Cleaned data and results are written to a tag-specific folder so that runs
# with different pipelines never overwrite each other.
RUN_TAG = "nomuscle"
CLEAN_DATA_DIR = PROJECT_ROOT / "data" / "clean" / f"ds00007526_{RUN_TAG}"
RESULT_DIR     = PROJECT_ROOT / f"results_{RUN_TAG}"

CACHE_DIR    = CLEAN_DATA_DIR / "participant_cache"   # preprocessed EEG windows
FEATURES_DIR = CLEAN_DATA_DIR / "features"            # participant-level features
CV_SPLITS_DIR = CLEAN_DATA_DIR / "cv_splits"
QC_DIR       = CLEAN_DATA_DIR / "qc_report"

for d in [LOG_DIR, RESULT_DIR, CACHE_DIR, FEATURES_DIR, CV_SPLITS_DIR, QC_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Cleaned output of the MultimodalFoG dataset, used only by the EMG control.
FOG_CLEAN_DATA_DIR = PROJECT_ROOT / "data" / "clean" / "MultimodalFoG"
FOG_EEG_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "Fz", "Cz", "Pz", "FC1", "FC2", "CP1", "CP2",
    "FC5", "FC6", "CP5", "CP6", "TP9", "TP10",
]

# ---------------------------------------------------------------------------
# Preprocessing of the resting-state and walking EEG
# ---------------------------------------------------------------------------
PREPROCESS = {
    "sf_target":      128,       # resampling rate, Hz
    "notch_freq":     50,        # notch frequency, Hz
    "bandpass_low":   0.5,       # band-pass, Hz
    "bandpass_high":  40.0,
    "ica_method":           "fastica",
    "ica_n_components":       15,     # number of ICA components
    "ica_max_iter":          800,
    "ica_eog_threshold":     3.0,     # z-score threshold of find_bads_eog
    "ica_max_exclude_frac":  0.20,    # largest fraction of components removed per recording
    "window_sec":     6.0,           # window length, s
    "step_sec":       3.0,           # window step, s
    "samples_per_window": 768,       # 128 Hz x 6 s
    "rest_peak_thresh_uv":  500,     # peak-amplitude threshold, rest, uV
    "walk_peak_thresh_uv": 1200,     # peak-amplitude threshold, walking, uV
    "adaptive_cap_uv":      2500,    # peak-amplitude cap of the adaptive recovery, uV
    "target_channel_ratio": 0.90,    # a target channel must be available in 90% of participants
    "target_n_channels":    60,      # number of channels in the common montage
}

# Five-fold cross-validation of the baseline models
CV = {
    "n_folds":     5,
    "random_seed": 42,
    "val_ratio":   0.20,             # validation share of the training participants
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger(name: str, log_dir: Path = LOG_DIR) -> logging.Logger:
    """Return a logger that writes both to the console and to logs/<name>_<timestamp>.log."""
    log_file = log_dir / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log"
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for handler in (logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.info(f"Log file: {log_file}")
    return logger
