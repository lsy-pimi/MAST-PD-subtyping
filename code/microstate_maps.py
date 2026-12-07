"""
microstate_maps.py - Prepare window-level data for the microstate analysis

For each participant and condition:
  1. Read the cleaned windowed EEG (n_win, 60 ch, 768 samples at 128 Hz)
  2. Band-pass to 1-20 Hz (the usual band for microstate analysis)
  3. Compute the GFP and extract maps at the GFP peaks (for clustering inside the training fold)
  4. Cache the downsampled float32 window data (for back-fitting)

* The processing is identical to that of the spectral features: the same windows and the same
  within-participant averaging; only the feature type changes, so that the 2 x 2 comparison is fair.

* Leakage control: this script **only extracts features and never clusters**. Microstate templates are
  learned separately inside each training fold (see microstate_lib.py) and never on all participants
  pooled together (clustering on pooled data, as in Meng or Nobukawa, is optimistic for group comparisons).

Usage:
    python microstate_maps.py [--max_windows 60] [--band 1 20] [--limit 0]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

sys.path.insert(0, str(Path(__file__).parent))
from config import CLEAN_DATA_DIR, setup_logger

logger = setup_logger("microstate_maps")
CACHE = CLEAN_DATA_DIR / "participant_cache"
OUT = CLEAN_DATA_DIR / "microstate_cache"
OUT.mkdir(parents=True, exist_ok=True)

TARGET_SF = 64          # microstates typically last 60-120 ms; 64 Hz is sufficient
MAX_MAPS = 600          # maximum number of peak maps per participant and condition used for clustering


def bandpass(x, sf, lo, hi, order=4):
    sos = butter(order, [lo / (sf / 2), hi / (sf / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, x, axis=-1)


# ---------- Channel completion ----------
_ALL60, _INFO = None, None


def init_montage():
    """A common 60-channel order and standard montage (MNE)."""
    global _ALL60, _INFO
    if _ALL60 is not None:
        return
    import mne
    df = pd.read_csv(str(CLEAN_DATA_DIR / "target_montage.tsv"), sep="\t")
    _ALL60 = df.sort_values("order")["channel"].tolist()
    _INFO = mne.create_info(_ALL60, sfreq=128, ch_types="eeg")
    _INFO.set_montage("standard_1005", on_missing="warn")


def complete_channels(X, avail):
    """Complete (C_sub, W, T) to the common 60 channels; missing channels are filled by spherical interpolation.

    Microstate analysis requires maps of identical dimension, but the bad channels removed differ
    across participants (only 6 channels are common to the whole 87-participant cohort), so completion is necessary.
    The interpolation weights do not depend on the data, so the windows are concatenated and interpolated once at negligible cost.
    """
    import mne
    init_montage()
    W, C, T = X.shape            # note: windows come first, shape (W, C, T)
    flat = X.transpose(1, 0, 2).reshape(C, W * T)
    full = np.zeros((len(_ALL60), W * T), dtype=float)
    for i, ch in enumerate(avail):
        if ch in _ALL60:
            full[_ALL60.index(ch)] = flat[i]
    missing = [c for c in _ALL60 if c not in set(avail)]
    if missing:
        raw = mne.io.RawArray(full, _INFO.copy(), verbose="ERROR")
        raw.info["bads"] = missing
        raw.interpolate_bads(reset_bads=True, verbose="ERROR")
        full = raw.get_data()
    return full.reshape(len(_ALL60), W, T).transpose(1, 0, 2)


def gfp(X):
    """Global field power: X (C, T) -> (T,)"""
    return X.std(axis=0, ddof=0)


def peak_maps(X, sf, min_dist_ms=10):
    """Extract normalised maps at local GFP peaks."""
    g = gfp(X)
    idx = np.where((g[1:-1] > g[:-2]) & (g[1:-1] >= g[2:]))[0] + 1
    min_d = max(1, int(min_dist_ms / 1000.0 * sf))
    sel, last = [], -10 ** 9
    for i in idx:
        if i - last >= min_d:
            sel.append(i); last = i
    if not sel:
        return np.zeros((0, X.shape[0]), dtype=np.float32)
    M = X[:, sel].T                                    # (n, C)
    M -= M.mean(axis=1, keepdims=True)                 # enforce the average reference
    nrm = np.linalg.norm(M, axis=1, keepdims=True)
    M = M / np.maximum(nrm, 1e-12)
    if len(M) > MAX_MAPS:                              # uniform subsampling to bound the clustering size
        pick = np.linspace(0, len(M) - 1, MAX_MAPS).astype(int)
        M = M[pick]
    return M.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_windows", type=int, default=60)
    ap.add_argument("--band", type=float, nargs=2, default=[1.0, 20.0])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    logger.info("=" * 66)
    logger.info(f"microstate_maps  band={args.band}  max_windows={args.max_windows}")
    logger.info("=" * 66)

    parts = pd.read_csv(str(CLEAN_DATA_DIR / "participants_clean.tsv"), sep="\t") \
        if (CLEAN_DATA_DIR / "participants_clean.tsv").exists() else None
    pids = sorted([p.name for p in CACHE.iterdir() if p.is_dir()])
    if args.limit:
        pids = pids[:args.limit]
    logger.info(f"Number of participants {len(pids)}")

    lo, hi = args.band
    sf_in = 128
    ds = sf_in // TARGET_SF                            # 2
    n_ok = 0
    for i, pid in enumerate(pids, 1):
        out_f = OUT / f"{pid}.npz"
        if out_f.exists() and not args.overwrite:
            n_ok += 1
            continue
        payload = {}
        meta_f = CACHE / pid / f"{pid}_meta.json"
        avail = json.load(open(str(meta_f)))["channels"] if meta_f.exists() else None
        for cond in ("rest", "walk"):
            f = CACHE / pid / f"{pid}_{cond}.npz"
            if not f.exists():
                continue
            X = np.load(str(f))["data"]                # (W, C, T)
            if X.ndim != 3:
                continue
            X = X[:args.max_windows]
            if avail is not None and X.shape[1] != len(avail):
                continue
            if avail is not None and len(avail) < 60:
                try:
                    X = complete_channels(X, avail)    # complete to the common 60 channels
                except Exception as e:
                    logger.warning(f"  {pid}/{cond}: channel completion failed ({e}), "
                                   f"X={X.shape} avail={len(avail)}, skipped")
                    continue
            # 1-20 Hz band-pass (applied at the original sampling rate to avoid filter distortion after aliasing)
            Xf = bandpass(X, sf_in, lo, hi)
            # Downsample 128 -> 64
            Xd = resample_poly(Xf, 1, ds, axis=-1).astype(np.float32)
            maps = []
            for w in range(Xd.shape[0]):
                m = peak_maps(Xd[w], TARGET_SF)
                if len(m):
                    maps.append(m)
            payload[f"{cond}_data"] = Xd
            payload[f"{cond}_maps"] = np.vstack(maps).astype(np.float32) if maps \
                else np.zeros((0, Xd.shape[1]), np.float32)
        if not payload:
            continue
        np.savez_compressed(str(out_f), **payload)
        n_ok += 1
        if i % 20 == 0 or i == len(pids):
            logger.info(f"  {i}/{len(pids)}  done {n_ok}")
    logger.info(f"\nFinished: {n_ok} participants, cache folder {OUT}")


if __name__ == "__main__":
    import pandas as pd
    main()
