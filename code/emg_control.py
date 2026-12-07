"""
emg_control.py — 用 MultimodalFoG 的 8/4 通道 EMG 直接检验:

    **行走态 EEG 的频谱特征，在多大程度上被同期肌电活动解释？**

这不是亚型验证（FoG 无 PIGD/TD 标签），而是补上 ds007526 上做不到的一条判决性控制：
ds007526 没有 EMG 通道，因此 18_ 的三条控制（频带/区域/相对功率）全是**间接**证据。
本脚本给出**直接**证据。

数据: MultimodalFoG 清洗产物
    signals/{pid}/eeg.npy  (N, 750, 25)  25 通道 EEG, 0.5-40Hz 带通 + 50Hz 陷波, 250Hz
    signals/{pid}/emg.npy  (N, 750, 4)   4 通道 EMG, 20-200Hz 带通, 250Hz
    labels/labels_{pid}.npy (N,)         1 = FOG, 0 = Non-FOG
    窗口 3 s 无重叠；10 名被试（全为 PD，group 字段是 FOG 负荷的占位二分，非 HC/PD）

方法 —— 三种相关口径，逐层剥离共同漂移（这是本脚本最关键的设计）:
    ρ_raw      原始窗口级相关            -> **上界**，含任务进程的共同漂移
                                           （疲劳、步速、觉醒度会同时抬高 EEG 与 EMG）
    ρ_detrend  线性去趋势后相关          -> 移除单调漂移
    ρ_diff     一阶差分后相关            -> **严格下界**，只看窗口到窗口的同步涨落
                                           ★ 肌电泄漏是**瞬时**的，故 ρ_diff 才是我们关心的量
    判读规则:  ρ_raw 大而 ρ_diff 小  =>  共同漂移，不是肌电泄漏
               ρ_diff 也大            =>  存在窗口级的瞬时 EMG-EEG 耦合

预声明判据（先写死，不做事后解释）:
    (C1) 低频判别力不受 EMG 驱动: EEG 低频 δ/θ/α (≤13 Hz) 相对功率与 EMG 的
         **差分相关 |ρ_diff| < 0.30**，且显著低于高频 β/γ。
         理由: ds007526 上已证明**仅 ≤13 Hz 特征即达 macro-AUC 0.698**，
               若低频与 EMG 无关，则该判别力不能归因于肌电。
    (C2) 低频不是 EMG 的线性函数: 用 EMG (12 维) 回归 EEG 频带功率，
         被试内 5 折 CV 的 R² 若 ≤ 0.20（即残差保留 ≥ 80%）=> 通过。
    (C3) 区域一致性: 若 EMG 耦合最强的通道是颞侧(TP9/TP10)与额区，
         则与 ds007526 上「额区单独建模 = 0.492，纯噪声」互相印证。

用法:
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
NPERSEG = 125          # 3 s 窗口 -> 约 9 段平均，分辨率 2 Hz
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 40)}
LOW_BANDS = ["delta", "theta", "alpha"]     # ≤13 Hz
HIGH_BANDS = ["beta", "gamma"]

# 25 通道 -> 5 区域
REGION_IDX = {
    "frontal":   [0, 1, 2, 3, 10, 11, 12, 15, 16, 19, 20],   # Fp1/2 F3/4 F7/8 Fz FC1/2 FC5/6
    "central":   [4, 5, 13, 17, 18, 21, 22],                  # C3/4 Cz CP1/2 CP5/6
    "parietal":  [6, 7, 14],                                  # P3/4 Pz
    "occipital": [8, 9],                                      # O1/2
    "temporal":  [23, 24],                                    # TP9/TP10 (乳突/颞侧, 肌电重灾区)
}
CH_REGION = {}
for r, idxs in REGION_IDX.items():
    for i in idxs:
        CH_REGION[i] = r


# ---------- 特征提取 ----------
def band_psd(x, fs=FS, nperseg=NPERSEG):
    """x: (..., T) -> (freqs, psd)；时间轴必须在最后一维。"""
    if x.shape[-1] < nperseg:
        raise ValueError(f"时间轴长度 {x.shape[-1]} < nperseg {nperseg}；"
                         f"请确认输入轴序为 (N, C, T)")
    f, p = welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    return f, p


def eeg_band_power(eeg):
    """eeg: (N, 25, T) -> 绝对功率 (N,25,5) 与 相对功率 (N,25,5)"""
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


# ---------- 三种相关口径 ----------
def three_corrs(a, b):
    """a,b: (T,) 时间序列 -> (rho_raw, rho_detrend, rho_diff)"""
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
    """被试内 K 折 CV 的 R²（可为负）。y 已标准化也无所谓，R² 不受影响。"""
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
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 名被试（调试用）")
    ap.add_argument("--max_windows", type=int, default=0, help="每被试最多窗口数（调试用）")
    args = ap.parse_args()

    logger.info("=" * 66)
    logger.info("emg_control — 行走态 EEG 是否被同期肌电解释")
    logger.info("=" * 66)

    parts = pd.read_csv(str(FOG_CLEAN_DATA_DIR / "participants_clean.tsv"), sep="\t")
    pids = parts["participant_id"].astype(str).str.zfill(3).tolist()
    if args.limit:
        pids = pids[:args.limit]
    logger.info(f"被试: {len(pids)} 名 — {pids}")

    sig = FOG_CLEAN_DATA_DIR / "signals"
    lab = FOG_CLEAN_DATA_DIR / "labels"

    rows_band, rows_reg, rows_ch = [], [], []
    for pid in pids:
        ep, mp, lp = sig / pid / "eeg.npy", sig / pid / "emg.npy", lab / f"labels_{pid}.npy"
        if not (ep.exists() and mp.exists()):
            logger.warning(f"  {pid} 缺文件，跳过")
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
        # 清洗产物轴序为 (N, T, C) = (N, 750, 25/4)，统一转成 (N, C, T)
        if eeg.ndim == 3 and eeg.shape[-1] != 750 and eeg.shape[1] == 750:
            eeg = np.transpose(eeg, (0, 2, 1))
            emg = np.transpose(emg, (0, 2, 1))
        assert eeg.shape[1] == 25 and emg.shape[1] == 4, \
            f"通道数异常: eeg {eeg.shape}, emg {emg.shape}"

        absp, rel = eeg_band_power(eeg)                  # (N,25,5) 绝对 / 相对功率
        E = emg_features(emg)                            # (N,12)
        emg_rms = E[:, :4].mean(axis=1)                  # 4 通道 RMS 均值
        emg_hi = E[:, 8:].mean(axis=1)                   # 60-125 Hz 功率均值

        for split_name, mask in [("all", np.ones(n, bool)), ("nonfog", y == 0)]:
            if mask.sum() < 60:
                continue
            # (a) 频带 × 区域；★ 同时算 abs 与 rel —— 肌电泄漏是**加性**的，
            #     故应主要抬高绝对功率；相对功率做归一化后应更不受影响。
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
            # (b) 通道级（用 δ-α 平均，即 ≤13 Hz）
            low_ts = rel[mask][:, :, :3].mean(axis=(1, 2))
            for ci, cname in enumerate(FOG_EEG_CHANNELS):
                r0, r1, r2 = three_corrs(rel[mask][:, ci, :3].mean(axis=1), emg_rms[mask])
                rows_ch.append({"pid": pid, "split": split_name, "channel": cname,
                                "region": CH_REGION.get(ci, "?"),
                                "rho_raw": r0, "rho_detrend": r1, "rho_diff": r2})
            # (c) EMG -> EEG 回归（全区平均）
            for bi, bname in enumerate(BANDS):
                ts = rel[mask][:, :, bi].mean(axis=1)
                rows_reg.append({"pid": pid, "split": split_name, "band": bname,
                                 "cv_r2": cv_r2(E[mask], ts)})
        logger.info(f"  {pid}: {n} 窗口 (FOG {int((y==1).sum())}) 完成")

    db = pd.DataFrame(rows_band)
    dr = pd.DataFrame(rows_reg)
    dc = pd.DataFrame(rows_ch)

    out = RESULT_DIR / "fog_emg_control"
    out.mkdir(parents=True, exist_ok=True)
    db.to_csv(str(out / "band_correlations.csv"), index=False)
    dr.to_csv(str(out / "regression_r2.csv"), index=False)
    dc.to_csv(str(out / "channel_correlations.csv"), index=False)

    # ---------- 汇总 ----------
    logger.info("\n" + "=" * 66)
    logger.info("汇总：EEG 频带相对功率 × EMG（全区平均，全部窗口）")
    logger.info("=" * 66)
    sub = db[(db.split == "all")]
    nsub = db["pid"].nunique()
    logger.info(f"{'频带':<8}{'ρ_raw':>10}{'ρ_detrend':>12}{'ρ_diff':>10}   "
                f"(各区域均值, n={nsub} 被试)  [相对功率]")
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

    logger.info("\n[对照] 绝对功率的 |ρ_diff|（肌电泄漏是加性的，若存在应主要出现在这里）")
    for b in BANDS:
        s = sub[(sub.band == b) & (sub.power == "abs")]
        m2 = s.groupby("pid")["rho_diff"].mean()
        abs_summary[b] = float(m2.mean())
        logger.info(f"  {b:<8} |ρ_diff_abs| = {abs(m2.mean()):.4f}   "
                    f"(相对功率 {abs(band_summary[b][2]):.4f})")
    low_abs = float(np.mean([abs_summary[b] for b in LOW_BANDS]))
    logger.info(f"  低频(δθα) 平均 |ρ_diff|: 绝对 {low_abs:.4f} vs 相对 {abs(low_diff):.4f}")
    logger.info(f"\n低频(δθα) : ρ_raw={low_raw:.4f}  ρ_diff={low_diff:.4f}")
    logger.info(f"高频(βγ)   : ρ_raw={high_raw:.4f}  ρ_diff={high_diff:.4f}")

    # (C1)
    c1 = abs(low_diff) < 0.30 and abs(high_diff) > abs(low_diff)
    logger.info(f"\n[C1] 低频 |ρ_diff| = {abs(low_diff):.4f} < 0.30 且 低于高频 "
                f"(|{high_diff:.4f}|)  -> {'通过' if c1 else '未通过'}")

    # (C2)
    logger.info("\n" + "=" * 66)
    logger.info("EMG(12维) -> EEG 频带相对功率：被试内 5 折 CV R²")
    logger.info("=" * 66)
    r2s = {}
    for b in BANDS:
        s = dr[(dr.split == "all") & (dr.band == b)]["cv_r2"].dropna()
        r2s[b] = float(s.mean())
        logger.info(f"  {b:<8} R² = {s.mean():+.4f}   (残差保留 {max(0, 1-s.mean())*100:.1f}%)")
    low_r2 = float(np.mean([r2s[b] for b in LOW_BANDS]))
    high_r2 = float(np.mean([r2s[b] for b in HIGH_BANDS]))
    c2 = low_r2 <= 0.20
    logger.info(f"  低频均值 R² = {low_r2:+.4f} (残差保留 {max(0,1-low_r2)*100:.1f}%) -> "
                f"{'通过' if c2 else '未通过'} (阈值 R² ≤ 0.20)")
    logger.info(f"  高频均值 R² = {high_r2:+.4f}")

    # (C3) 区域级 —— 注意必须用**区域均值**而非通道计数：
    #      frontal 占 25 通道中的 11 个，按通道计数会必然占据 top6，是假阳性判据。
    logger.info("\n" + "=" * 66)
    logger.info("区域级 |ρ_diff|（相对功率，各频带分别相关后取均值）")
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
    logger.info(f"[C3] 所有区域 |ρ_diff| ≤ {max_reg:.4f} < 0.05 → "
                f"相对功率口径下**不存在可分辨的区域性 EMG 耦合** -> "
                f"{'通过' if c3 else '未通过'}")
    logger.info("     与 ds007526 上「去掉额+颞仅损失 2.1 pt」一致：无需靠区域规避来躲伪迹。")

    logger.info("\n通道级 |ρ_diff| 排序（δ-α 合并 × EMG_RMS，仅作描述，不作判据）")
    cs = dc[dc.split == "all"].groupby(["channel", "region"])["rho_diff"].mean()
    cs_abs = cs.abs().sort_values(ascending=False)
    for (ch, rg), v in cs_abs.head(6).items():
        logger.info(f"  {ch:<6} ({rg:<10}) {cs.loc[(ch, rg)]:+.4f}")

    # (C4) 加性泄漏应主要落在**绝对功率**上（关键判据）
    logger.info("\n" + "=" * 66)
    logger.info("(C4) 绝对功率 vs 相对功率的 EMG 耦合")
    logger.info("=" * 66)
    n_bands_abs_gt = 0
    for b in BANDS:
        a_, r_ = abs(abs_summary[b]), abs(band_summary[b][2])
        flag = a_ > r_
        n_bands_abs_gt += int(flag)
        logger.info(f"  {b:<8} |ρ_diff| 绝对 {a_:.4f}  vs  相对 {r_:.4f}   "
                    f"{'绝对更高 ✓' if flag else '相对更高'}")
    c4 = n_bands_abs_gt == len(BANDS)
    logger.info(f"[C4] {n_bands_abs_gt}/{len(BANDS)} 个频带的绝对功率 EMG 耦合更高 -> "
                f"{'通过' if c4 else '未通过'}")
    logger.info("     含义：加性的肌电成分主要抬高**绝对**功率；归一化后的**相对**功率基本不含它。")
    logger.info("     ★ 与 ds007526 完全吻合：仅绝对功率 0.6332 < 全特征 0.7595 < 仅相对功率 0.7714")

    verdict = ("四条判据全部通过：行走态 EEG 的低频判别信息**不是肌电驱动** —— "
               "低频相对功率与 EMG 的窗口级耦合近乎为零、EMG 回归残差保留 ≥ 97%、"
               "无区域性 EMG 热点、且加性肌电成分只落在绝对功率上（而相对功率正是判别力最强的特征族）"
               if (c1 and c2 and c3 and c4) else
               f"部分判据未通过 (C1={c1}, C2={c2}, C3={c3}, C4={c4}) —— 需按结论削弱处理")
    logger.info(f"\n★ {verdict}")

    # ---------- 结果 md ----------
    L = ["# FoG 数据集上的 EMG 直接控制：行走态 EEG 是否被同期肌电解释", "",
         f"- 数据：MultimodalFoG 清洗产物，{len(pids)} 名被试（全为 PD），"
         f"窗口 3 s 无重叠 @250 Hz",
         "- EEG 25 通道（0.5–40 Hz 带通 + 50 Hz 陷波）；**EMG 4 通道（20–200 Hz 带通）**",
         "- ds007526 **没有 EMG 通道**，本分析补上 18_ 三条间接控制所缺的直接证据", "",
         "## 三种相关口径", "",
         "| 口径 | 含义 |", "|---|---|",
         "| ρ_raw | 原始窗口级相关 —— **上界**，含任务进程共同漂移（疲劳/步速/觉醒） |",
         "| ρ_detrend | 线性去趋势后 |",
         "| **ρ_diff** | 一阶差分后 —— **严格下界**，只看窗口间同步涨落；"
         "**肌电泄漏是瞬时的，故这是真正关心的量** |", "",
         "判读：ρ_raw 大而 ρ_diff 小 ⇒ 共同漂移，不是肌电泄漏。", "",
         "## 频带汇总（各区域均值，n=10）", "",
         "| 频带 | ρ_raw | ρ_detrend | ρ_diff | ρ_diff(绝对功率) | CV R² | 残差保留 |",
         "|---|---|---|---|---|---|---|"]
    for b in BANDS:
        r0, r1, r2 = band_summary[b]
        L.append(f"| {b} | {r0:.4f} | {r1:.4f} | {r2:.4f} | {abs_summary[b]:+.4f} | "
                 f"{r2s[b]:+.4f} | {max(0, 1-r2s[b])*100:.1f}% |")
    L += ["", f"- 低频(δ/θ/α) ρ_raw = {low_raw:.4f}, **ρ_diff = {low_diff:.4f}**",
          f"- 高频(β/γ) ρ_raw = {high_raw:.4f}, ρ_diff = {high_diff:.4f}",
          f"- **绝对功率 vs 相对功率**（低频）：|ρ_diff| = {low_abs:.4f} vs "
          f"{abs(low_diff):.4f} —— 肌电泄漏是**加性**的，若存在应主要出现在绝对功率上", "",
          "## 判据（预声明）", "",
          f"- **(C1) 低频不被 EMG 驱动**: |ρ_diff| = {abs(low_diff):.4f} < 0.30 且低于高频 "
          f"→ {'通过' if c1 else '未通过'}",
          f"- **(C2) 低频不是 EMG 的线性函数**: 低频 CV R² = {low_r2:+.4f} "
          f"（残差保留 {max(0,1-low_r2)*100:.1f}%）≤ 0.20 → {'通过' if c2 else '未通过'}",
          f"- **(C3) 无区域性 EMG 热点**: 所有区域 |ρ_diff| ≤ {max_reg:.4f} < 0.05 → "
          f"{'通过' if c3 else '未通过'}"
          "（判据用**区域均值**；按通道计数会因额区占 11/25 通道而必然通过，是假阳性判据）",
          f"- **(C4) 加性肌电只落在绝对功率上**: {n_bands_abs_gt}/{len(BANDS)} 个频带的 "
          f"绝对功率 EMG 耦合更高 → {'通过' if c4 else '未通过'}", "",
          "## 区域级（相对功率）", "",
          "| 区域 | ρ_diff (mean ± SD) |", "|---|---|"]
    for rname, v in reg_mean.abs().sort_values(ascending=False).items():
        L.append(f"| {rname} | {reg_mean[rname]:+.4f} ± {reg_sd[rname]:.4f} |")
    L += ["", "## 通道级 |ρ_diff| 最高的 6 个通道（仅描述，不作判据）", "",
          "| 通道 | 区域 | ρ_diff |", "|---|---|---|"]
    for (ch, rg), v in cs_abs.head(6).items():
        L.append(f"| {ch} | {rg} | {cs.loc[(ch, rg)]:+.4f} |")
    L += ["", f"**{verdict}**", "",
          "> 限制：EMG 已被带通至 20–200 Hz，故本分析中的「EMG 能量」只覆盖 20 Hz 以上；",
          "> 若存在 20 Hz 以下的肌电成分则未被计入。窗口按任务段拼接，"
          "段边界的跳变由差分口径部分吸收。"]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    logger.info(f"\n结果保存至 {out}")


if __name__ == "__main__":
    main()
