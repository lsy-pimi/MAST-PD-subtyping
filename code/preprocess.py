"""
preprocess.py - EEG preprocessing and quality control

Input:
    data/raw/ds00007526/               # read-only, never overwritten
        ├── participants.tsv            # 144 participants
        └── sub-XXX/eeg/*.set           # raw EEGLAB EEG (250 Hz, 65 ch)

Output:
    data/clean/ds00007526/
        ├── participants_clean.tsv      # 132 participants after screening
        ├── target_montage.tsv          # 60-channel target montage
        ├── participant_cache/          # preprocessed participant-level cache (.npz)
        │   ├── sub-002_rest.npz
        │   ├── sub-002_walk.npz
        │   └── sub-002_meta.json
        └── qc_report/                  # quality-control report
            ├── window_counts.tsv
            ├── bad_channels.tsv
            └── qc_summary.md

Log:
    logs/preprocess_<timestamp>.log

Pipeline (Section 2.2 and Table 2 of the manuscript):
    1. Load participants.tsv and keep participants with both rest and walk (133 -> 132)
    2. Per participant: load the EEGLAB .set -> resample 128 Hz -> 50 Hz notch -> 0.5-40 Hz band-pass -> average reference
    3. ICA artefact removal (find_bads_eog / find_bads_muscle detection, set ica.exclude, then ica.apply)
    4. Bad-channel detection (robust amplitude statistics) + channel alignment between rest and walk
    5. 6 s windowing (3 s step, 768 samples)
    6. Window-level quality control (reject > 500 uV in rest, > 1200 uV in walk, adaptive recovery cap 2500 uV)
    7. Define the 60-channel target montage (>= 90% availability)
    8. Save the participant-level cache and the quality-control report
"""
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# ---- Project paths and logging ----
sys.path.insert(0, str(Path(__file__).parent))
from config import (
    RAW_DATA_DIR, CLEAN_DATA_DIR, CACHE_DIR, QC_DIR,
    PREPROCESS, setup_logger,
)

warnings.filterwarnings("ignore")
logger = setup_logger("preprocess")

try:
    import mne
    logger.info(f"MNE version: {mne.__version__}")
except ImportError:
    logger.error("Please install MNE-Python: pip install mne")
    sys.exit(1)


# ============================================================
# 1. Participant screening
# ============================================================
def select_paired_participants() -> pd.DataFrame:
    """
    Select from participants.tsv the participants who have both task-rest and task-walk EEG.
    Returns a DataFrame with participant_id, subject_id, group, age, sex, ...
    """
    tsv_path = RAW_DATA_DIR / "participants.tsv"
    df = pd.read_csv(str(tsv_path), sep="\t")
    logger.info(f"Original cohort: {len(df)} participants (HC={sum(df['group']=='HC')}, PD={sum(df['group']=='PD')})")

    paired = []
    for _, row in df.iterrows():
        sub = row["participant_id"]
        eeg_dir = RAW_DATA_DIR / sub / "eeg"
        if not eeg_dir.is_dir():
            continue
        files = os.listdir(str(eeg_dir))
        has_rest = any("task-rest" in f for f in files)
        has_walk = any("task-walk" in f for f in files)
        if has_rest and has_walk:
            paired.append(row)

    df_paired = pd.DataFrame(paired).reset_index(drop=True)
    logger.info(f"After strict rest-walk selection: {len(df_paired)} participants "
                f"(HC={sum(df_paired['group']=='HC')}, PD={sum(df_paired['group']=='PD')})")
    return df_paired


# ============================================================
# 2. EEG preprocessing of a single participant
# ============================================================
def load_and_preprocess(sub_id: str, condition: str) -> mne.io.Raw | None:
    """
    Load the EEG of one participant in one condition and preprocess it.
    Condition: 'rest' or 'walk'
    Returns: an MNE Raw object (128 Hz, band-pass + notch + average reference applied)
    """
    eeg_dir = RAW_DATA_DIR / sub_id / "eeg"
    set_file = eeg_dir / f"{sub_id}_task-{condition}_eeg.set"
    if not set_file.exists():
        return None

    raw = mne.io.read_raw_eeglab(str(set_file), preload=True, verbose=False)
    logger.info(f"  {sub_id} task-{condition}: {raw.info['nchan']} ch, "
                f"{raw.info['sfreq']:.0f} Hz, {raw.times[-1]:.1f} s")

    # Drop non-EEG reference channels; keep the EOG channels for automatic ICA artefact detection
    eog_chs = [ch for ch in raw.ch_names if ch.upper().startswith("EOG")]
    ref_chs = [ch for ch in raw.ch_names if ch.upper() in ("VREF", "REF")]
    if ref_chs:
        raw.drop_channels(ref_chs)
        logger.info(f"    Removed reference channels: {ref_chs}")
    if eog_chs:
        # Mark as type eog: excluded from average referencing and from the ICA fit
        raw.set_channel_types({ch: "eog" for ch in eog_chs}, verbose=False)
        logger.info(f"    EOG channels kept for ICA detection: {eog_chs}")

    # Resample to 128 Hz
    raw.resample(PREPROCESS["sf_target"], verbose=False)

    # 50 Hz notch
    raw.notch_filter(PREPROCESS["notch_freq"], verbose=False)

    # 0.5-40 Hz band-pass
    raw.filter(PREPROCESS["bandpass_low"], PREPROCESS["bandpass_high"],
               method="fir", verbose=False)

    # Average reference
    raw.set_eeg_reference("average", verbose=False)

    return raw


# ============================================================
# 3. ICA artefact removal
# ============================================================
def apply_ica(raw: mne.io.Raw) -> mne.io.Raw:
    """
    Apply ICA to the EEG and automatically detect and remove eye, muscle and other non-neural artefacts.

    Detection strategy (conservative):
        1. Prefer ica.find_bads_eog(), which detects eye-movement components through the EOG channels;
        2. Optionally use ica.find_bads_muscle() to detect muscle components (common during walking);
        3. Cap the number of components removed per record to preserve neural information.
    The detected component indices are written to ica.exclude and ica.apply() is then called.
    """
    eog_chs = [ch for ch in raw.ch_names if ch.upper().startswith("EOG")]
    n_ch = raw.info["nchan"]
    duration = raw.times[-1]

    raw_out = raw
    # ICA needs enough channels and enough data length
    if n_ch >= 4 and duration >= 10:
        try:
            # Fit ICA on EEG channels only (EOG and other non-EEG channels are excluded)
            raw_eeg = raw.copy().pick_types(eeg=True, meg=False, verbose=False)
            n_eeg = raw_eeg.info["nchan"]
            if n_eeg < 4:
                logger.info("    Too few EEG channels, ICA skipped")
            else:
                n_components = min(n_eeg - 1, PREPROCESS["ica_n_components"])
                ica = mne.preprocessing.ICA(
                    n_components=n_components,
                    method=PREPROCESS["ica_method"],
                    max_iter=PREPROCESS["ica_max_iter"],
                    random_state=42,
                    verbose=False,
                )
                ica.fit(raw_eeg, verbose=False)

                exclude = set()
                # (1) Automatic detection of EOG-correlated components
                if eog_chs:
                    try:
                        eog_inds, eog_scores = ica.find_bads_eog(
                            raw, ch_name=eog_chs,
                            threshold=PREPROCESS["ica_eog_threshold"],
                            measure="zscore", verbose=False)
                        exclude.update(eog_inds)
                        scores_txt = (np.round(np.asarray(eog_scores), 2).tolist()
                                      if eog_scores is not None else [])
                        logger.info(f"    find_bads_eog components: {eog_inds} (scores={scores_txt})")
                    except Exception as e:
                        logger.warning(f"    find_bads_eog failed: {e}")
                # (2) Automatic detection of muscle components (optional)
                if PREPROCESS.get("ica_use_muscle", False):
                    try:
                        muscle_inds, _ = ica.find_bads_muscle(raw_eeg, verbose=False)
                        if muscle_inds:
                            exclude.update(muscle_inds)
                            logger.info(f"    find_bads_muscle components: {muscle_inds}")
                    except Exception as e:
                        logger.warning(f"    find_bads_muscle failed: {e}")

                # (3) Cap the number of removed components (conservative strategy)
                max_exclude = max(1, int(round(n_components * PREPROCESS["ica_max_exclude_frac"])))
                exclude = sorted(exclude)
                if len(exclude) > max_exclude:
                    exclude = exclude[:max_exclude]
                    logger.info(f"    Removal capped at {max_exclude} components")

                ica.exclude = exclude
                raw_out = ica.apply(raw_eeg, exclude=ica.exclude, verbose=False)
                logger.info(f"    ICA done, {len(ica.exclude)} components removed: {ica.exclude}")
        except Exception as e:
            logger.warning(f"    ICA failed ({e}), using filtered data")
            raw_out = raw
    else:
        logger.info(f"    Not enough channels or data length, ICA skipped")

    # Only EEG is used downstream; drop the EOG channels
    leftover = [ch for ch in eog_chs if ch in raw_out.ch_names]
    if leftover:
        raw_out.drop_channels(leftover)
    return raw_out


# ============================================================
# 4. Bad-channel detection
# ============================================================
def detect_bad_channels(raw: mne.io.Raw) -> list[str]:
    """
    Detect bad channels from robust channel-amplitude statistics.
    Returns: list of bad channel names
    """
    data = raw.get_data()
    ch_names = raw.ch_names

    # Robust statistics: median absolute deviation (MAD)
    median_amp = np.median(np.abs(data), axis=1)
    mad = np.median(np.abs(np.abs(data) - median_amp[:, None]), axis=1)

    # Channel amplitude deviates too much (MAD-based z-score > 3.5)
    mad_safe = np.where(mad > 0, mad, 1e-10)
    z_scores = np.abs(data.std(axis=1) - median_amp) / (1.4826 * mad_safe + 1e-10)

    bad_idx = np.where(z_scores > 3.5)[0]
    # Zero channel variance (flat)
    flat_idx = np.where(data.std(axis=1) < 1e-10)[0]
    bad_idx = np.unique(np.concatenate([bad_idx, flat_idx]))

    bad_chs = [ch_names[i] for i in bad_idx]
    if bad_chs:
        logger.info(f"    Bad channels: {bad_chs}")
    return bad_chs


# ============================================================
# 5. Windowing and quality control
# ============================================================
def segment_and_qc(raw: mne.io.Raw, condition: str) -> np.ndarray:
    """
    Split the continuous EEG into 6 s overlapping windows (3 s step).
    Window-level quality control: remove non-finite, flat and over-threshold windows.
    Returns: a numpy array of shape (n_windows, n_channels, n_samples)
    """
    sf = int(raw.info["sfreq"])
    win_samples = int(PREPROCESS["window_sec"] * sf)
    step_samples = int(PREPROCESS["step_sec"] * sf)
    data = raw.get_data()  # (n_channels, n_total_samples)
    n_total = data.shape[1]

    peak_thresh = (PREPROCESS["rest_peak_thresh_uv"] if condition == "rest"
                   else PREPROCESS["walk_peak_thresh_uv"])  # uV -> but MNE uses V
    peak_thresh_v = peak_thresh * 1e-6  # convert to V (the default MNE unit)
    adaptive_cap = PREPROCESS["adaptive_cap_uv"] * 1e-6

    windows = []
    rejected = 0
    for start in range(0, n_total - win_samples + 1, step_samples):
        seg = data[:, start:start + win_samples].copy()

        # Quality-control checks
        if not np.all(np.isfinite(seg)):
            rejected += 1
            continue
        if np.ptp(seg) < 1e-10:
            rejected += 1
            continue
        peak_amp = np.max(np.abs(seg))
        if peak_amp > peak_thresh_v:
            rejected += 1
            continue

        windows.append(seg)

    # Adaptive recovery: if too few clean windows remain
    if len(windows) == 0:
        logger.info(f"    No accepted windows, starting adaptive recovery (cap {adaptive_cap*1e6:.0f} uV)")
        for start in range(0, n_total - win_samples + 1, step_samples):
            seg = data[:, start:start + win_samples].copy()
            if not np.all(np.isfinite(seg)):
                continue
            peak_amp = np.max(np.abs(seg))
            if peak_amp <= adaptive_cap:
                windows.append(seg)

    windows = np.array(windows) if windows else np.zeros((0, data.shape[0], win_samples))
    logger.info(f"    {condition}: {len(windows)} windows kept, {rejected} rejected "
                f"(shape: {windows.shape})")
    return windows


# ============================================================
# 6. Target montage definition
# ============================================================
def define_target_montage(participant_channels: dict) -> list[str]:
    """
    Define the target montage from channel availability (present in >= 90% of participants).
    Returns: list of target channel names (at most target_n_channels)
    """
    from collections import Counter
    n_participants = len(participant_channels)
    ch_counter = Counter()
    for chs in participant_channels.values():
        for ch in chs:
            ch_counter[ch] += 1

    threshold = PREPROCESS["target_channel_ratio"] * n_participants
    target_chs = [ch for ch, count in ch_counter.most_common() if count >= threshold]
    # Truncate to the target number of channels
    if len(target_chs) > PREPROCESS["target_n_channels"]:
        target_chs = target_chs[:PREPROCESS["target_n_channels"]]

    logger.info(f"Target montage: {len(target_chs)} channels (availability threshold {threshold:.1f}/{n_participants})")
    return sorted(target_chs)


# ============================================================
# 7. Channel alignment to the target montage
# ============================================================
def align_to_montage(windows: np.ndarray, raw_chs: list[str],
                     target_chs: list[str]) -> np.ndarray:
    """
    Arrange the EEG windows in the target-montage order; missing channels are zero-filled.
    Returns: (n_windows, n_target_channels, n_samples)
    """
    ch_map = {ch: i for i, ch in enumerate(raw_chs)}
    n_win, _, n_samp = windows.shape
    aligned = np.zeros((n_win, len(target_chs), n_samp), dtype=windows.dtype)
    for j, tch in enumerate(target_chs):
        if tch in ch_map:
            aligned[:, j, :] = windows[:, ch_map[tch], :]
    return aligned


# ============================================================
# Main pipeline
# ============================================================
def main():
    logger.info("=" * 60)
    logger.info("preprocess - EEG preprocessing and quality control")
    logger.info("=" * 60)

    # Step 1: participant screening
    df_participants = select_paired_participants()

    all_channels = {}
    qc_records = []
    bad_channel_log = []
    window_count_log = []
    excluded = []

    # Steps 2-6: preprocessing of each participant
    for idx, row in df_participants.iterrows():
        sub_id = row["participant_id"]
        group = row["group"]
        logger.info(f"\n[{idx+1}/{len(df_participants)}] {sub_id} ({group})")

        try:
            # Load and preprocess both conditions
            raw_rest = load_and_preprocess(sub_id, "rest")
            raw_walk = load_and_preprocess(sub_id, "walk")

            if raw_rest is None or raw_walk is None:
                logger.warning(f"  {sub_id}: EEG file missing, skipped")
                excluded.append((sub_id, "missing_eeg"))
                continue

            # ICA
            raw_rest = apply_ica(raw_rest)
            raw_walk = apply_ica(raw_walk)

            # Bad-channel detection
            bad_rest = detect_bad_channels(raw_rest)
            bad_walk = detect_bad_channels(raw_walk)
            bad_union = sorted(set(bad_rest) | set(bad_walk))
            if bad_union:
                raw_rest.drop_channels(bad_union, on_missing="ignore")
                raw_walk.drop_channels(bad_union, on_missing="ignore")
                bad_channel_log.append({
                    "participant_id": sub_id, "bad_rest": ",".join(bad_rest),
                    "bad_walk": ",".join(bad_walk), "bad_union": ",".join(bad_union)
                })

            # === Fix P1: unify the channel order before windowing ===
            # Use the rest channel order as the reference, take the rest-and-walk intersection and force walk
            # into the same order, so that (a) the channel axis of the two condition arrays is identical and
            # (b) meta["channels"] matches the data axis strictly (no alphabetical ordering assumed).
            walk_set = set(raw_walk.ch_names)
            common_chs = [ch for ch in raw_rest.ch_names if ch in walk_set]
            if not common_chs:
                logger.warning(f"  {sub_id}: no common rest/walk channels, excluded")
                excluded.append((sub_id, "no_common_channels"))
                continue
            raw_rest.pick_channels(common_chs)
            raw_walk.pick_channels(common_chs)
            raw_walk.reorder_channels(common_chs)
            all_channels[sub_id] = list(common_chs)

            # Windowing + quality control (channel order already fixed to common_chs)
            win_rest = segment_and_qc(raw_rest, "rest")
            win_walk = segment_and_qc(raw_walk, "walk")

            # Check that enough windows remain
            if len(win_rest) == 0 or len(win_walk) == 0:
                logger.warning(f"  {sub_id}: too few windows (rest={len(win_rest)}, walk={len(win_walk)}), excluded")
                excluded.append((sub_id, "insufficient_windows"))
                continue

            # Record the number of windows
            window_count_log.append({
                "participant_id": sub_id, "group": group,
                "n_rest_windows": len(win_rest), "n_walk_windows": len(win_walk),
                "n_channels": len(common_chs),
            })

            # Save the cache
            cache_dir = CACHE_DIR / sub_id
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez(str(cache_dir / f"{sub_id}_rest.npz"), data=win_rest)
            np.savez(str(cache_dir / f"{sub_id}_walk.npz"), data=win_walk)
            meta = {
                "participant_id": sub_id,
                "group": group,
                # Key point: common_chs is the true order of the data axis (pick_channels/reorder before windowing),
                # which guarantees a strict one-to-one match between meta["channels"] and the channel axis of the npz.
                "channels": list(common_chs),
                "n_rest_windows": int(len(win_rest)),
                "n_walk_windows": int(len(win_walk)),
                "sfreq": PREPROCESS["sf_target"],
                "window_samples": PREPROCESS["samples_per_window"],
            }
            with open(cache_dir / f"{sub_id}_meta.json", "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)

            qc_records.append({
                "participant_id": sub_id, "group": group,
                "status": "ok",
                "n_rest_windows": len(win_rest),
                "n_walk_windows": len(win_walk),
            })

        except Exception as e:
            logger.error(f"  {sub_id}: processing failed: {e}", exc_info=True)
            excluded.append((sub_id, str(e)))

    # Step 7: define the target montage
    target_chs = define_target_montage(all_channels)
    pd.DataFrame({"channel": target_chs, "order": range(len(target_chs))}) \
      .to_csv(str(CLEAN_DATA_DIR / "target_montage.tsv"), sep="\t", index=False)
    logger.info(f"Target montage saved to {CLEAN_DATA_DIR / 'target_montage.tsv'}")

    # Save the cleaned participant table
    ok_subs = [r["participant_id"] for r in qc_records]
    df_clean = df_participants[df_participants["participant_id"].isin(ok_subs)].reset_index(drop=True)
    df_clean.to_csv(str(CLEAN_DATA_DIR / "participants_clean.tsv"), sep="\t", index=False)
    logger.info(f"Participants after cleaning: {len(df_clean)} "
                f"(HC={sum(df_clean['group']=='HC')}, PD={sum(df_clean['group']=='PD')})")

    # Save the quality-control report
    if window_count_log:
        pd.DataFrame(window_count_log).to_csv(
            str(QC_DIR / "window_counts.tsv"), sep="\t", index=False)
    if bad_channel_log:
        pd.DataFrame(bad_channel_log).to_csv(
            str(QC_DIR / "bad_channels.tsv"), sep="\t", index=False)

    qc_summary = (f"# Quality-control report\n\n"
                  f"- Original participants: {len(df_participants)}\n"
                  f"- Final participants: {len(df_clean)} (HC={sum(df_clean['group']=='HC')}, "
                  f"PD={sum(df_clean['group']=='PD')})\n"
                  f"- Excluded: {len(excluded)}\n"
                  f"- Number of target channels: {len(target_chs)}\n"
                  f"- Exclusion details: {excluded}\n")
    with open(QC_DIR / "qc_summary.md", "w", encoding="utf-8") as f:
        f.write(qc_summary)

    logger.info(f"Quality-control report saved to {QC_DIR}")
    logger.info("preprocess finished.")


if __name__ == "__main__":
    main()
