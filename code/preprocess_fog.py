# -*- coding: utf-8 -*-
"""preprocess_fog.py - Preprocessing of the MultimodalFoG dataset (Zhang et al., 2022, Sci. Data).

Input (read-only): data/raw/MultimodalFoG/<participant>/task_*.txt, 61 comma-separated columns at 500 Hz.
  columns 2-26: 25 EEG channels, 27/28/30/31: 4 EMG channels, 60: label (1 = FOG, 0 = non-FOG)

Processing: EEG 0.5-40 Hz band-pass + 50 Hz notch, EMG 20-200 Hz band-pass, resampling to 250 Hz,
z-scoring per file, 3 s non-overlapping windows. A FOG episode shorter than 5 s is ignored, and a
window is labelled FOG when more than half of its samples belong to a valid episode.
Participants 002 and 005 are excluded because their FOG episodes are shorter than 5 s.

Output: data/clean/MultimodalFoG/
  signals/<participant>/eeg.npy   (n_windows, 750, 25)
  signals/<participant>/emg.npy   (n_windows, 750, 4)
  labels/labels_<participant>.npy (n_windows,)
  participants_clean.tsv          one row per participant with the window counts
"""
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from config import FOG_PREPROCESS, FOG_CLEAN_DATA_DIR, FOG_RAW_DATA_DIR, setup_logger

warnings.filterwarnings("ignore")
logger = setup_logger("preprocess_fog")

P = FOG_PREPROCESS
SIGNALS_DIR = FOG_CLEAN_DATA_DIR / "signals"
LABELS_DIR = FOG_CLEAN_DATA_DIR / "labels"
COLS = P["eeg_cols"] + P["emg_cols"] + [P["label_col"]]
FOG_MIN_SAMPLES = int(P["sf_target"] * P["fog_min_sec"])


def read_raw_file(path):
    """Read one raw file and skip the index and timestamp columns."""
    return pd.read_csv(path, usecols=COLS, header=None, dtype=np.float64).values


def participant_files(pid):
    """Return the task files of one participant; some participants have an ON/OFF sub-folder."""
    files = []
    for item in sorted(os.listdir(FOG_RAW_DATA_DIR / pid)):
        path = FOG_RAW_DATA_DIR / pid / item
        if path.is_dir():
            files += sorted(str(p) for p in path.glob("*.txt"))
        elif item.endswith(".txt"):
            files.append(str(path))
    return files


def bandpass(data, band, fs, order=4):
    sos = signal.butter(order, [band[0] / (fs / 2), band[1] / (fs / 2)], btype="band", output="sos")
    return signal.sosfiltfilt(sos, data, axis=0)


def notch(data, freq, fs, quality=30):
    b, a = signal.iirnotch(freq / (fs / 2), quality)
    return signal.filtfilt(b, a, data, axis=0)


def zscore(data):
    std = np.std(data, axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (data - np.mean(data, axis=0, keepdims=True)) / std


def valid_fog_mask(labels, min_samples):
    """Mark the samples that belong to a FOG episode lasting at least min_samples."""
    mask = np.zeros(len(labels))
    edges = np.flatnonzero(np.diff(np.r_[0, labels, 0]))
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start >= min_samples:
            mask[start:end] = 1.0
    return mask


def process_participant(pid):
    eeg_seg, emg_seg, labels_seg = [], [], []
    files = participant_files(pid)
    for k, path in enumerate(files):
        raw = read_raw_file(path)
        n_eeg = len(P["eeg_cols"])
        eeg, emg, lab = raw[:, :n_eeg], raw[:, n_eeg:-1], raw[:, -1]

        eeg = notch(bandpass(eeg, P["eeg_bandpass"], P["sf_original"]), P["eeg_notch"], P["sf_original"])
        emg = bandpass(emg, P["emg_bandpass"], P["sf_original"])

        # resample to the target rate and z-score each file
        factor = P["sf_original"] // P["sf_target"]
        eeg = zscore(signal.decimate(eeg, factor, axis=0, ftype="iir"))
        emg = zscore(signal.decimate(emg, factor, axis=0, ftype="iir"))
        lab = np.round(signal.decimate(lab.reshape(-1, 1), factor, axis=0, ftype="iir")).astype(int).ravel()

        mask = valid_fog_mask(lab, FOG_MIN_SAMPLES)
        win = P["samples_per_window"]
        for start in range(0, win * (len(lab) // win), win):
            eeg_seg.append(eeg[start:start + win])
            emg_seg.append(emg[start:start + win])
            labels_seg.append(1 if mask[start:start + win].mean() > 0.5 else 0)
        logger.info(f"  {pid} [{k + 1}/{len(files)}] {Path(path).name}: "
                    f"{len(lab) // win} windows, FOG samples {int(mask.sum())}")

    eeg = np.asarray(eeg_seg, dtype=np.float32)
    emg = np.asarray(emg_seg, dtype=np.float32)
    lab = np.asarray(labels_seg, dtype=np.int32)
    (SIGNALS_DIR / pid).mkdir(parents=True, exist_ok=True)
    np.save(SIGNALS_DIR / pid / "eeg.npy", eeg)
    np.save(SIGNALS_DIR / pid / "emg.npy", emg)
    np.save(LABELS_DIR / f"labels_{pid}.npy", lab)

    n_fog = int((lab == 1).sum())
    logger.info(f"  {pid}: {len(lab)} windows (FOG {n_fog}, non-FOG {len(lab) - n_fog})")
    return {"participant_id": pid, "n_windows": int(len(lab)), "n_fog": n_fog,
            "n_nonfog": int(len(lab) - n_fog), "fog_ratio": round(n_fog / max(len(lab), 1), 4)}


def main():
    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = [process_participant(pid) for pid in P["used_patients"]]
    df = pd.DataFrame(rows)
    df.to_csv(FOG_CLEAN_DATA_DIR / "participants_clean.tsv", sep="\t", index=False)
    summary = {"participants": len(df), "windows": int(df.n_windows.sum()),
               "fog_windows": int(df.n_fog.sum()), "excluded_participants": P["excluded_patients"],
               "elapsed_s": round(time.time() - t0, 1)}
    (FOG_CLEAN_DATA_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Finished: {summary}")


if __name__ == "__main__":
    main()
