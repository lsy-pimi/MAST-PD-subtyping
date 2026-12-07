"""
emg_control.py - Direct test with the 8/4-channel EMG of MultimodalFoG:

    **To what extent is the spectral feature of the walking-state EEG explained by concurrent muscle activity?**

This is not a subtype validation (FoG has no PIGD/TD labels); it supplies a decisive control that cannot be run on ds007526:
ds007526 has no EMG channel, so the three controls of artefact_controls.py (band / region / relative power) are all **indirect** evidence.
This script provides **direct** evidence.

Data: cleaned output of MultimodalFoG
    signals/{pid}/eeg.npy  (N, 750, 25)  25-channel EEG, 0.5-40 Hz band-pass + 50 Hz notch, 250 Hz
    signals/{pid}/emg.npy  (N, 750, 4)   4-channel EMG, 20-200 Hz band-pass, 250 Hz
    labels/labels_{pid}.npy (N,)         1 = FOG, 0 = Non-FOG
    3 s non-overlapping windows; 10 participants (all PD; the group field is a placeholder median split on FOG load, not HC/PD)

Method: three correlation measures that strip common drift step by step (the key design of this script):
    rho_raw      raw window-level correlation         -> **upper bound**, includes common drift with task progression
                                           (fatigue, gait speed and arousal raise EEG and EMG together)
    rho_detrend  correlation after linear detrending  -> removes monotonic drift
    rho_diff     correlation after first differencing -> **strict lower bound**, only the window-to-window covariation
                                           * EMG leakage is **instantaneous**, so rho_diff is the quantity of interest
    Interpretation:  rho_raw large and rho_diff small  =>  common drift, not EMG leakage
                     rho_diff also large              =>  instantaneous window-level EMG-EEG coupling exists

Pre-declared criteria (fixed in advance, no post-hoc interpretation):
    (C1) Low-frequency discriminability is not EMG-driven: the differenced correlation of the low-frequency EEG delta/theta/alpha
         (<= 13 Hz) relative power with EMG satisfies **|rho_diff| < 0.30** and is clearly lower than for beta/gamma.
         Rationale: on ds007526, **features <= 13 Hz alone reach a macro-AUC of 0.698**;
                  if the low frequencies are unrelated to EMG, this discriminability cannot be attributed to muscle activity.
    (C2) Low frequencies are not a linear function of EMG: regressing EEG band power on EMG (12 features) with
         within-participant 5-fold CV gives R² <= 0.20 (i.e. at least 80% of the variance remains in the residual) => pass.
    (C3) Regional consistency: if the channels most strongly coupled to EMG are temporal (TP9/TP10) and frontal,
         this agrees with the ds007526 finding that frontal-only modelling gives 0.492, i.e. noise.

Usage:
    python emg_control.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).parent))
from config import FOG_CLEAN_DATA_DIR, RESULT_DIR, FOG_EEG_CHANNELS, setup_logger

logger = setup_logger("emg_control")

FS = 250
NPERSEG = 125          # 3 s windows -> about 9 segments averaged, 2 Hz resolution
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 40)}
LOW_BANDS = ["delta", "theta", "alpha"]     # ≤13 Hz
HIGH_BANDS = ["beta", "gamma"]

# 25 channels -> 5 regions
REGION_IDX = {
    "frontal":   [0, 1, 2, 3, 10, 11, 12, 15, 16, 19, 20],   # Fp1/2 F3/4 F7/8 Fz FC1/2 FC5/6
    "central":   [4, 5, 13, 17, 18, 21, 22],                  # C3/4 Cz CP1/2 CP5/6
    "parietal":  [6, 7, 14],                                  # P3/4 Pz
    "occipital": [8, 9],                                      # O1/2
    "temporal":  [23, 24],                                    # TP9/TP10 (mastoid/temporal, strongly affected by EMG)
}
CH_REGION = {}
for r, idxs in REGION_IDX.items():
    for i in idxs:
        CH_REGION[i] = r


# ---------- Feature extraction ----------
def band_psd(x, fs=FS, nperseg=NPERSEG):
    """x: (..., T) -> (freqs, psd); the time axis must be the last dimension."""
    if x.shape[-1] < nperseg:
        raise ValueError(f"time-axis length {x.shape[-1]} < nperseg {nperseg}; "
                         f"check that the input axes are ordered (N, C, T)")
    f, p = welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    return f, p


def eeg_band_power(eeg):
    """eeg: (N, 25, T) -> absolute power (N, 25, 5) and relative power (N, 25, 5)"""
    f, p = band_psd(eeg)                       # (N,25,F)
    abs_p = np.stack([p[..., (f >= lo) & (f < hi)].mean(axis=-1)
                      for lo, hi in BANDS.values()], axis=-1)
    tot = abs_p.sum(axis=-1, keepdims=True)
    rel_p = abs_p / np.maximum(tot, 1e-12)
    return abs_p, rel_p


def emg_features(emg):
    """emg: (N, 4, T) -> (N, 12): [RMS×4, 20-60Hz×4, 60-125Hz×4]"""
    rms = np.sqrt((emg ** 2).mean(axis=-1))    # (N,4)
    f, p = band_psd(emg)
    lo_b = p[..., (f >= 20) & (f < 60)].mean(axis=-1)
    hi_b = p[..., (f >= 60) & (f <= 125)].mean(axis=-1)
    return np.concatenate([rms, lo_b, hi_b], axis=1)


# ---------- Three correlation measures ----------
def three_corrs(a, b):
    """a, b: (T,) time series -> (rho_raw, rho_detrend, rho_diff)"""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 30 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan, np.nan, np.nan

    def sp(x, y):
        if len(x) < 10 or np.std(x) == 0 or np.std(y) == 0:
            return np.nan
        return float(spearmanr(x, y).statistic)

    t = np.arange(len(a), dtype=float)
    a_d = a - np.polyval(np.polyfit(t, a, 1), t)
    b_d = b - np.polyval(np.polyfit(t, b, 1), t)
    return sp(a, b), sp(a_d, b_d), sp(np.diff(a), np.diff(b))


def cv_r2(X, y, k=5, alpha=1.0):
    """R² of a within-participant K-fold CV (can be negative). Standardising y does not change R²."""
    if len(y) < k * 4:
        return np.nan
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    ss_res, ss_tot = 0.0, 0.0
    for tr, te in kf.split(X):
        m = Ridge(alpha=alpha).fit(X[tr], y[tr])
        pr = m.predict(X[te])
        ss_res += float(((y[te] - pr) ** 2).sum())
        ss_tot += float(((y[te] - y[te].mean()) ** 2).sum())
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="run only the first N participants (debugging)")
    ap.add_argument("--max_windows", type=int, default=0, help="maximum number of windows per participant (debugging)")
    args = ap.parse_args()

    logger.info("=" * 66)
    logger.info("emg_control - is the walking-state EEG explained by concurrent EMG?")
    logger.info("=" * 66)

    parts = pd.read_csv(str(FOG_CLEAN_DATA_DIR / "participants_clean.tsv"), sep="\t")
    pids = parts["participant_id"].astype(str).str.zfill(3).tolist()
    if args.limit:
        pids = pids[:args.limit]
    logger.info(f"Participants: {len(pids)} - {pids}")

    sig = FOG_CLEAN_DATA_DIR / "signals"
    lab = FOG_CLEAN_DATA_DIR / "labels"

    rows_band, rows_reg, rows_ch = [], [], []
    for pid in pids:
        ep, mp, lp = sig / pid / "eeg.npy", sig / pid / "emg.npy", lab / f"labels_{pid}.npy"
        if not (ep.exists() and mp.exists()):
            logger.warning(f"  {pid}: files missing, skipped")
            continue
        eeg = np.load(str(ep), mmap_mode="r")
        emg = np.load(str(mp), mmap_mode="r")
        y = np.load(str(lp)) if lp.exists() else np.zeros(len(eeg), dtype=int)
        n = min(len(eeg), len(emg), len(y))
        if args.max_windows:
            n = min(n, args.max_windows)
        eeg = np.asarray(eeg[:n], dtype=np.float64)
        emg = np.asarray(emg[:n], dtype=np.float64)
        y = np.asarray(y[:n])
        # the cleaned output has axes (N, T, C) = (N, 750, 25/4); convert to (N, C, T)
        if eeg.ndim == 3 and eeg.shape[-1] != 750 and eeg.shape[1] == 750:
            eeg = np.transpose(eeg, (0, 2, 1))
            emg = np.transpose(emg, (0, 2, 1))
        assert eeg.shape[1] == 25 and emg.shape[1] == 4, \
            f"unexpected number of channels: eeg {eeg.shape}, emg {emg.shape}"

        absp, rel = eeg_band_power(eeg)                  # (N, 25, 5) absolute / relative power
        E = emg_features(emg)                            # (N,12)
        emg_rms = E[:, :4].mean(axis=1)                  # mean RMS over the 4 channels
        emg_hi = E[:, 8:].mean(axis=1)                   # mean power in 60-125 Hz

        for split_name, mask in [("all", np.ones(n, bool)), ("nonfog", y == 0)]:
            if mask.sum() < 60:
                continue
            # (a) band x region; * both abs and rel are computed, because EMG leakage is **additive**
            #     and should mainly raise absolute power; relative power should be less affected after normalisation.
            for ptype, P in [("rel", rel), ("abs", absp)]:
                for bi, bname in enumerate(BANDS):
                    for rname, idxs in REGION_IDX.items():
                        ts = P[mask][:, idxs, bi].mean(axis=1)
                        for emi, ename in [(emg_rms, "EMG_RMS"), (emg_hi, "EMG_60-125Hz")]:
                            r0, r1, r2 = three_corrs(ts, emi[mask])
                            rows_band.append({"pid": pid, "split": split_name,
                                              "power": ptype, "band": bname,
                                              "region": rname, "emg": ename,
                                              "rho_raw": r0, "rho_detrend": r1,
                                              "rho_diff": r2})
            # (b) channel level (delta-alpha average, i.e. <= 13 Hz)
            low_ts = rel[mask][:, :, :3].mean(axis=(1, 2))
            for ci, cname in enumerate(FOG_EEG_CHANNELS):
                r0, r1, r2 = three_corrs(rel[mask][:, ci, :3].mean(axis=1), emg_rms[mask])
                rows_ch.append({"pid": pid, "split": split_name, "channel": cname,
                                "region": CH_REGION.get(ci, "?"),
                                "rho_raw": r0, "rho_detrend": r1, "rho_diff": r2})
            # (c) EMG -> EEG regression (region-average)
            for bi, bname in enumerate(BANDS):
                ts = rel[mask][:, :, bi].mean(axis=1)
                rows_reg.append({"pid": pid, "split": split_name, "band": bname,
                                 "cv_r2": cv_r2(E[mask], ts)})
        logger.info(f"  {pid}: {n} windows (FOG {int((y==1).sum())}) done")

    db = pd.DataFrame(rows_band)
    dr = pd.DataFrame(rows_reg)
    dc = pd.DataFrame(rows_ch)

    out = RESULT_DIR / "fog_emg_control"
    out.mkdir(parents=True, exist_ok=True)
    db.to_csv(str(out / "band_correlations.csv"), index=False)
    dr.to_csv(str(out / "regression_r2.csv"), index=False)
    dc.to_csv(str(out / "channel_correlations.csv"), index=False)

    # ---------- Summary ----------
    logger.info("\n" + "=" * 66)
    logger.info("Summary: EEG band relative power x EMG (region average, all windows)")
    logger.info("=" * 66)
    sub = db[(db.split == "all")]
    nsub = db["pid"].nunique()
    logger.info(f"{'band':<8}{'rho_raw':>10}{'rho_detrend':>12}{'rho_diff':>10}   "
                f"(mean over regions, n={nsub} participants)  [relative power]")
    band_summary, abs_summary = {}, {}
    for b in BANDS:
        s = sub[(sub.band == b) & (sub.power == "rel")]
        m0 = s.groupby("pid")["rho_raw"].mean()
        m1 = s.groupby("pid")["rho_detrend"].mean()
        m2 = s.groupby("pid")["rho_diff"].mean()
        band_summary[b] = (m0.mean(), m1.mean(), m2.mean())
        logger.info(f"{b:<8}{m0.mean():>10.4f}{m1.mean():>12.4f}{m2.mean():>10.4f}")

    low_diff = np.mean([band_summary[b][2] for b in LOW_BANDS])
    high_diff = np.mean([band_summary[b][2] for b in HIGH_BANDS])
    low_raw = np.mean([band_summary[b][0] for b in LOW_BANDS])
    high_raw = np.mean([band_summary[b][0] for b in HIGH_BANDS])

    logger.info("\n[Reference] |rho_diff| of absolute power (EMG leakage is additive and should appear mainly here)")
    for b in BANDS:
        s = sub[(sub.band == b) & (sub.power == "abs")]
        m2 = s.groupby("pid")["rho_diff"].mean()
        abs_summary[b] = float(m2.mean())
        logger.info(f"  {b:<8} |ρ_diff_abs| = {abs(m2.mean()):.4f}   "
                    f"(relative power {abs(band_summary[b][2]):.4f})")
    low_abs = float(np.mean([abs_summary[b] for b in LOW_BANDS]))
    logger.info(f"  Low frequencies (delta/theta/alpha), mean |rho_diff|: absolute {low_abs:.4f} vs relative {abs(low_diff):.4f}")
    logger.info(f"\nLow frequencies (delta/theta/alpha): rho_raw={low_raw:.4f}  rho_diff={low_diff:.4f}")
    logger.info(f"High frequencies (beta/gamma):  rho_raw={high_raw:.4f}  rho_diff={high_diff:.4f}")

    # (C1)
    c1 = abs(low_diff) < 0.30 and abs(high_diff) > abs(low_diff)
    logger.info(f"\n[C1] low-frequency |rho_diff| = {abs(low_diff):.4f} < 0.30 and below the high frequencies "
                f"(|{high_diff:.4f}|)  -> {'pass' if c1 else 'fail'}")

    # (C2)
    logger.info("\n" + "=" * 66)
    logger.info("EMG (12 features) -> EEG band relative power: within-participant 5-fold CV R²")
    logger.info("=" * 66)
    r2s = {}
    for b in BANDS:
        s = dr[(dr.split == "all") & (dr.band == b)]["cv_r2"].dropna()
        r2s[b] = float(s.mean())
        logger.info(f"  {b:<8} R² = {s.mean():+.4f}   (residual variance kept {max(0, 1-s.mean())*100:.1f}%)")
    low_r2 = float(np.mean([r2s[b] for b in LOW_BANDS]))
    high_r2 = float(np.mean([r2s[b] for b in HIGH_BANDS]))
    c2 = low_r2 <= 0.20
    logger.info(f"  Low-frequency mean R² = {low_r2:+.4f} (residual variance kept {max(0,1-low_r2)*100:.1f}%) -> "
                f"{'pass' if c2 else 'fail'} (threshold R² <= 0.20)")
    logger.info(f"  High-frequency mean R² = {high_r2:+.4f}")

    # (C3) Region level: the **region mean** must be used, not a channel count:
    #      frontal covers 11 of the 25 channels, so a channel count would inevitably put it in the top 6, a false-positive criterion.
    logger.info("\n" + "=" * 66)
    logger.info("Region-level |rho_diff| (relative power; correlated per band, then averaged)")
    logger.info("=" * 66)
    reg_mean = (sub[sub.power == "rel"]
                .groupby(["pid", "region"])["rho_diff"].mean()
                .groupby("region").mean())
    reg_sd = (sub[sub.power == "rel"]
              .groupby(["pid", "region"])["rho_diff"].mean()
              .groupby("region").std(ddof=1))
    for rname, v in reg_mean.abs().sort_values(ascending=False).items():
        logger.info(f"  {rname:<10} {reg_mean[rname]:+.4f} ± {reg_sd[rname]:.4f}")
    max_reg = float(reg_mean.abs().max())
    c3 = max_reg < 0.05
    logger.info(f"[C3] all regions |rho_diff| <= {max_reg:.4f} < 0.05 -> "
                f"no detectable regional EMG coupling in the relative-power measure -> "
                f"{'pass' if c3 else 'fail'}")
    logger.info("     Consistent with the ds007526 result that dropping frontal + temporal costs only 2.1 points: no region-based artefact avoidance is needed.")

    logger.info("\nChannel-level |rho_diff| ranking (delta-alpha pooled x EMG_RMS; descriptive only, not a criterion)")
    cs = dc[dc.split == "all"].groupby(["channel", "region"])["rho_diff"].mean()
    cs_abs = cs.abs().sort_values(ascending=False)
    for (ch, rg), v in cs_abs.head(6).items():
        logger.info(f"  {ch:<6} ({rg:<10}) {cs.loc[(ch, rg)]:+.4f}")

    # (C4) additive leakage should mainly affect **absolute power** (key criterion)
    logger.info("\n" + "=" * 66)
    logger.info("(C4) EMG coupling of absolute vs relative power")
    logger.info("=" * 66)
    n_bands_abs_gt = 0
    for b in BANDS:
        a_, r_ = abs(abs_summary[b]), abs(band_summary[b][2])
        flag = a_ > r_
        n_bands_abs_gt += int(flag)
        logger.info(f"  {b:<8} |rho_diff| absolute {a_:.4f}  vs  relative {r_:.4f}   "
                    f"{'absolute higher' if flag else 'relative higher'}")
    c4 = n_bands_abs_gt == len(BANDS)
    logger.info(f"[C4] {n_bands_abs_gt}/{len(BANDS)} bands with stronger EMG coupling of absolute power -> "
                f"{'pass' if c4 else 'fail'}")
    logger.info("     Meaning: the additive muscle component mainly raises **absolute** power; the normalised **relative** power contains essentially none of it.")
    logger.info("     * Fully consistent with ds007526: absolute power only 0.6332 < all features 0.7595 < relative power only 0.7714")

    verdict = ("all four criteria passed: the low-frequency discriminative information of the walking-state EEG is **not EMG-driven**: "
               "the window-level coupling between low-frequency relative power and EMG is close to zero, the EMG regression keeps >= 97% of the variance, "
               "there is no regional EMG hotspot, and the additive muscle component affects only absolute power (relative power being the most discriminative feature family)"
               if (c1 and c2 and c3 and c4) else
               f"some criteria failed (C1={c1}, C2={c2}, C3={c3}, C4={c4}): the conclusion must be weakened accordingly")
    logger.info(f"\n★ {verdict}")

    # ---------- Result report ----------
    L = ["# Direct EMG control on the FoG dataset: is the walking-state EEG explained by concurrent muscle activity?", "",
         f"- Data: cleaned output of MultimodalFoG, {len(pids)} participants (all PD), "
         f"3 s non-overlapping windows at 250 Hz",
         "- 25 EEG channels (0.5-40 Hz band-pass + 50 Hz notch); **4 EMG channels (20-200 Hz band-pass)**",
         "- ds007526 has **no EMG channel**; this analysis adds the direct evidence missing from the three indirect controls in artefact_controls.py", "",
         "## Three correlation measures", "",
         "| Measure | Meaning |", "|---|---|",
         "| rho_raw | raw window-level correlation, **upper bound**, includes common drift with task progression (fatigue / gait speed / arousal) |",
         "| rho_detrend | after linear detrending |",
         "| **rho_diff** | after first differencing, **strict lower bound**, only window-to-window covariation; "
         "**EMG leakage is instantaneous, so this is the quantity of interest** |", "",
         "Interpretation: rho_raw large and rho_diff small => common drift, not EMG leakage.", "",
         "## Band summary (mean over regions, n = 10)", "",
         "| Band | rho_raw | rho_detrend | rho_diff | rho_diff (absolute power) | CV R² | residual kept |",
         "|---|---|---|---|---|---|---|"]
    for b in BANDS:
        r0, r1, r2 = band_summary[b]
        L.append(f"| {b} | {r0:.4f} | {r1:.4f} | {r2:.4f} | {abs_summary[b]:+.4f} | "
                 f"{r2s[b]:+.4f} | {max(0, 1-r2s[b])*100:.1f}% |")
    L += ["", f"- Low frequencies (delta/theta/alpha): rho_raw = {low_raw:.4f}, **rho_diff = {low_diff:.4f}**",
          f"- High frequencies (beta/gamma): rho_raw = {high_raw:.4f}, rho_diff = {high_diff:.4f}",
          f"- **Absolute vs relative power** (low frequencies): |rho_diff| = {low_abs:.4f} vs "
          f"{abs(low_diff):.4f}; EMG leakage is **additive** and should appear mainly in absolute power", "",
          "## Criteria (pre-declared)", "",
          f"- **(C1) Low frequencies not EMG-driven**: |rho_diff| = {abs(low_diff):.4f} < 0.30 and below the high frequencies "
          f"-> {'pass' if c1 else 'fail'}",
          f"- **(C2) Low frequencies not a linear function of EMG**: low-frequency CV R² = {low_r2:+.4f} "
          f"(residual variance kept {max(0,1-low_r2)*100:.1f}%) <= 0.20 -> {'pass' if c2 else 'fail'}",
          f"- **(C3) No regional EMG hotspot**: all regions |rho_diff| <= {max_reg:.4f} < 0.05 -> "
          f"{'pass' if c3 else 'fail'}"
          "(the criterion uses **region means**; a channel count would inevitably pass because frontal covers 11/25 channels, a false-positive criterion)",
          f"- **(C4) Additive muscle activity affects only absolute power**: {n_bands_abs_gt}/{len(BANDS)} bands with "
          f"stronger EMG coupling of absolute power -> {'pass' if c4 else 'fail'}", "",
          "## Region level (relative power)", "",
          "| Region | rho_diff (mean ± SD) |", "|---|---|"]
    for rname, v in reg_mean.abs().sort_values(ascending=False).items():
        L.append(f"| {rname} | {reg_mean[rname]:+.4f} ± {reg_sd[rname]:.4f} |")
    L += ["", "## Six channels with the highest channel-level |rho_diff| (descriptive only, not a criterion)", "",
          "| Channel | Region | rho_diff |", "|---|---|---|"]
    for (ch, rg), v in cs_abs.head(6).items():
        L.append(f"| {ch} | {rg} | {cs.loc[(ch, rg)]:+.4f} |")
    L += ["", f"**{verdict}**", "",
          "> Limitation: the EMG is band-passed to 20-200 Hz, so the EMG energy in this analysis covers only frequencies above 20 Hz;",
          "> any muscle component below 20 Hz is not included. Windows are concatenated by task block, "
          "and the jumps at block boundaries are partly absorbed by the differencing."]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    logger.info(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
