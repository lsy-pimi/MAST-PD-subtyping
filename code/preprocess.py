"""
preprocess.py — EEG 预处理与质量控制

输入:
    03_数据/原始数据/PDEEG/             # 只读，不覆盖
        ├── participants.tsv            # 144 名参与者
        └── sub-XXX/eeg/*.set           # EEGLAB 原始 EEG (250 Hz, 65 ch)

输出:
    03_数据/清洗数据/PDEEG/
        ├── participants_clean.tsv      # 筛选后的 132 名参与者
        ├── target_montage.tsv          # 60 通道目标 montage
        ├── participant_cache/          # 预处理后的参与者级缓存 (.npz)
        │   ├── sub-002_rest.npz
        │   ├── sub-002_walk.npz
        │   └── sub-002_meta.json
        └── qc_report/                  # 质量控制报告
            ├── window_counts.tsv
            ├── bad_channels.tsv
            └── qc_summary.md

日志:
    05_日志/preprocess_<时间戳>.log

流程 (对应论文 Section 2.2, Table 2):
    1. 加载 participants.tsv，筛选同时有 rest+walk 的参与者 (133→132)
    2. 逐参与者加载 EEGLAB .set → 重采样 128 Hz → 50 Hz 陷波 → 0.5–40 Hz 带通 → 平均参考
    3. ICA 伪迹去除 (find_bads_eog/find_bads_muscle 自动检测, 设置 ica.exclude 后 ica.apply)
    4. 坏通道检测 (稳健幅度统计) + rest/walk 通道协调
    5. 6s 窗口分割 (3s 步长, 768 样本)
    6. 窗口级质控 (rest >500µV 剔除, walk >1200µV 剔除, 自适应恢复上限 2500µV)
    7. 定义 60 通道目标 montage (≥90% 可用性)
    8. 保存参与者级缓存 + 质控报告
"""
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# ---- 项目路径 & 日志 ----
sys.path.insert(0, str(Path(__file__).parent))
from config import (
    RAW_DATA_DIR, CLEAN_DATA_DIR, CACHE_DIR, QC_DIR,
    PREPROCESS, setup_logger,
)

warnings.filterwarnings("ignore")
logger = setup_logger("preprocess")

try:
    import mne
    logger.info(f"MNE 版本: {mne.__version__}")
except ImportError:
    logger.error("请安装 MNE-Python: pip install mne")
    sys.exit(1)


# ============================================================
# 1. 参与者筛选
# ============================================================
def select_paired_participants() -> pd.DataFrame:
    """
    从 participants.tsv 筛选同时有 task-rest 和 task-walk EEG 的参与者。
    返回 DataFrame: participant_id, subject_id, group, age, sex, ...
    """
    tsv_path = RAW_DATA_DIR / "participants.tsv"
    df = pd.read_csv(str(tsv_path), sep="\t")
    logger.info(f"原始队列: {len(df)} 人 (HC={sum(df['group']=='HC')}, PD={sum(df['group']=='PD')})")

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
    logger.info(f"严格 rest-walk 选择后: {len(df_paired)} 人 "
                f"(HC={sum(df_paired['group']=='HC')}, PD={sum(df_paired['group']=='PD')})")
    return df_paired


# ============================================================
# 2. 单参与者 EEG 预处理
# ============================================================
def load_and_preprocess(sub_id: str, condition: str) -> mne.io.Raw | None:
    """
    加载单个参与者的某个条件的 EEG 数据并执行预处理。
    条件: 'rest' 或 'walk'
    返回: MNE Raw 对象 (128 Hz, 带通+陷波+平均参考后)
    """
    eeg_dir = RAW_DATA_DIR / sub_id / "eeg"
    set_file = eeg_dir / f"{sub_id}_task-{condition}_eeg.set"
    if not set_file.exists():
        return None

    raw = mne.io.read_raw_eeglab(str(set_file), preload=True, verbose=False)
    logger.info(f"  {sub_id} task-{condition}: {raw.info['nchan']} ch, "
                f"{raw.info['sfreq']:.0f} Hz, {raw.times[-1]:.1f} s")

    # 移除非 EEG 参考通道；保留 EOG 通道供 ICA 自动伪迹检测使用
    eog_chs = [ch for ch in raw.ch_names if ch.upper().startswith("EOG")]
    ref_chs = [ch for ch in raw.ch_names if ch.upper() in ("VREF", "REF")]
    if ref_chs:
        raw.drop_channels(ref_chs)
        logger.info(f"    移除参考通道: {ref_chs}")
    if eog_chs:
        # 标记为 eog 类型: 不参与平均参考，也不参与 ICA 拟合
        raw.set_channel_types({ch: "eog" for ch in eog_chs}, verbose=False)
        logger.info(f"    保留 EOG 通道供 ICA 检测: {eog_chs}")

    # 重采样 128 Hz
    raw.resample(PREPROCESS["sf_target"], verbose=False)

    # 50 Hz 陷波
    raw.notch_filter(PREPROCESS["notch_freq"], verbose=False)

    # 0.5–40 Hz 带通
    raw.filter(PREPROCESS["bandpass_low"], PREPROCESS["bandpass_high"],
               method="fir", verbose=False)

    # 平均参考
    raw.set_eeg_reference("average", verbose=False)

    return raw


# ============================================================
# 3. ICA 伪迹去除
# ============================================================
def apply_ica(raw: mne.io.Raw) -> mne.io.Raw:
    """
    对 EEG 数据应用 ICA，自动检测并去除眼电/肌电等非神经伪迹。

    检测策略 (保守):
        1. 优先使用 ica.find_bads_eog() 基于 EOG 通道相关检测眼动成分;
        2. 可选使用 ica.find_bads_muscle() 检测肌电成分 (行走态常见);
        3. 限制单条记录去除成分数上限, 保留神经信息。
    检测到的成分索引写入 ica.exclude 后执行 ica.apply()。
    """
    eog_chs = [ch for ch in raw.ch_names if ch.upper().startswith("EOG")]
    n_ch = raw.info["nchan"]
    duration = raw.times[-1]

    raw_out = raw
    # ICA 需要足够的通道数和时长
    if n_ch >= 4 and duration >= 10:
        try:
            # 仅用 EEG 通道拟合 ICA (排除 EOG 等非 EEG 通道)
            raw_eeg = raw.copy().pick_types(eeg=True, meg=False, verbose=False)
            n_eeg = raw_eeg.info["nchan"]
            if n_eeg < 4:
                logger.info("    EEG 通道不足，跳过 ICA")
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
                # (1) EOG 相关成分自动检测
                if eog_chs:
                    try:
                        eog_inds, eog_scores = ica.find_bads_eog(
                            raw, ch_name=eog_chs,
                            threshold=PREPROCESS["ica_eog_threshold"],
                            measure="zscore", verbose=False)
                        exclude.update(eog_inds)
                        scores_txt = (np.round(np.asarray(eog_scores), 2).tolist()
                                      if eog_scores is not None else [])
                        logger.info(f"    find_bads_eog 成分: {eog_inds} (scores={scores_txt})")
                    except Exception as e:
                        logger.warning(f"    find_bads_eog 失败: {e}")
                # (2) 肌电成分自动检测 (可选)
                if PREPROCESS.get("ica_use_muscle", False):
                    try:
                        muscle_inds, _ = ica.find_bads_muscle(raw_eeg, verbose=False)
                        if muscle_inds:
                            exclude.update(muscle_inds)
                            logger.info(f"    find_bads_muscle 成分: {muscle_inds}")
                    except Exception as e:
                        logger.warning(f"    find_bads_muscle 失败: {e}")

                # (3) 限制去除成分数量上限 (保守策略)
                max_exclude = max(1, int(round(n_components * PREPROCESS["ica_max_exclude_frac"])))
                exclude = sorted(exclude)
                if len(exclude) > max_exclude:
                    exclude = exclude[:max_exclude]
                    logger.info(f"    限制去除成分至 {max_exclude} 个")

                ica.exclude = exclude
                raw_out = ica.apply(raw_eeg, exclude=ica.exclude, verbose=False)
                logger.info(f"    ICA 完成, 去除 {len(ica.exclude)} 个成分: {ica.exclude}")
        except Exception as e:
            logger.warning(f"    ICA 失败 ({e}), 使用滤波后数据")
            raw_out = raw
    else:
        logger.info(f"    通道或时长不足，跳过 ICA")

    # 后续流程仅使用 EEG, 移除 EOG 通道
    leftover = [ch for ch in eog_chs if ch in raw_out.ch_names]
    if leftover:
        raw_out.drop_channels(leftover)
    return raw_out


# ============================================================
# 4. 坏通道检测
# ============================================================
def detect_bad_channels(raw: mne.io.Raw) -> list[str]:
    """
    基于稳健通道幅度统计检测坏通道。
    返回: 坏通道名列表
    """
    data = raw.get_data()
    ch_names = raw.ch_names

    # 稳健统计: 中位数绝对偏差 (MAD)
    median_amp = np.median(np.abs(data), axis=1)
    mad = np.median(np.abs(np.abs(data) - median_amp[:, None]), axis=1)

    # 通道幅度偏离过大 (z-score > 3.5 based on MAD)
    mad_safe = np.where(mad > 0, mad, 1e-10)
    z_scores = np.abs(data.std(axis=1) - median_amp) / (1.4826 * mad_safe + 1e-10)

    bad_idx = np.where(z_scores > 3.5)[0]
    # 通道方差为零 (平坦)
    flat_idx = np.where(data.std(axis=1) < 1e-10)[0]
    bad_idx = np.unique(np.concatenate([bad_idx, flat_idx]))

    bad_chs = [ch_names[i] for i in bad_idx]
    if bad_chs:
        logger.info(f"    坏通道: {bad_chs}")
    return bad_chs


# ============================================================
# 5. 窗口分割与质控
# ============================================================
def segment_and_qc(raw: mne.io.Raw, condition: str) -> np.ndarray:
    """
    将连续 EEG 分割为 6s 重叠窗口 (3s 步长)。
    窗口级质控: 移除非有限值、平坦信号、超阈值窗口。
    返回: (n_windows, n_channels, n_samples) numpy 数组
    """
    sf = int(raw.info["sfreq"])
    win_samples = int(PREPROCESS["window_sec"] * sf)
    step_samples = int(PREPROCESS["step_sec"] * sf)
    data = raw.get_data()  # (n_channels, n_total_samples)
    n_total = data.shape[1]

    peak_thresh = (PREPROCESS["rest_peak_thresh_uv"] if condition == "rest"
                   else PREPROCESS["walk_peak_thresh_uv"])  # µV → 但 MNE 用 V
    peak_thresh_v = peak_thresh * 1e-6  # 转为 V (MNE 默认单位)
    adaptive_cap = PREPROCESS["adaptive_cap_uv"] * 1e-6

    windows = []
    rejected = 0
    for start in range(0, n_total - win_samples + 1, step_samples):
        seg = data[:, start:start + win_samples].copy()

        # 质控检查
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

    # 自适应恢复: 如果干净窗口太少
    if len(windows) == 0:
        logger.info(f"    无合格窗口, 启动自适应恢复 (上限 {adaptive_cap*1e6:.0f} µV)")
        for start in range(0, n_total - win_samples + 1, step_samples):
            seg = data[:, start:start + win_samples].copy()
            if not np.all(np.isfinite(seg)):
                continue
            peak_amp = np.max(np.abs(seg))
            if peak_amp <= adaptive_cap:
                windows.append(seg)

    windows = np.array(windows) if windows else np.zeros((0, data.shape[0], win_samples))
    logger.info(f"    {condition}: {len(windows)} 窗口保留, {rejected} 剔除 "
                f"(形状: {windows.shape})")
    return windows


# ============================================================
# 6. 目标 Montage 定义
# ============================================================
def define_target_montage(participant_channels: dict) -> list[str]:
    """
    基于通道可用性定义目标 montage (≥90% 参与者共有)。
    返回: 目标通道名列表 (≤ target_n_channels 个)
    """
    from collections import Counter
    n_participants = len(participant_channels)
    ch_counter = Counter()
    for chs in participant_channels.values():
        for ch in chs:
            ch_counter[ch] += 1

    threshold = PREPROCESS["target_channel_ratio"] * n_participants
    target_chs = [ch for ch, count in ch_counter.most_common() if count >= threshold]
    # 截取到目标通道数
    if len(target_chs) > PREPROCESS["target_n_channels"]:
        target_chs = target_chs[:PREPROCESS["target_n_channels"]]

    logger.info(f"目标 montage: {len(target_chs)} 通道 (可用性阈值 {threshold:.1f}/{n_participants})")
    return sorted(target_chs)


# ============================================================
# 7. 通道对齐到目标 Montage
# ============================================================
def align_to_montage(windows: np.ndarray, raw_chs: list[str],
                     target_chs: list[str]) -> np.ndarray:
    """
    将 EEG 窗口按目标 montage 排列，缺失通道补零。
    返回: (n_windows, n_target_channels, n_samples)
    """
    ch_map = {ch: i for i, ch in enumerate(raw_chs)}
    n_win, _, n_samp = windows.shape
    aligned = np.zeros((n_win, len(target_chs), n_samp), dtype=windows.dtype)
    for j, tch in enumerate(target_chs):
        if tch in ch_map:
            aligned[:, j, :] = windows[:, ch_map[tch], :]
    return aligned


# ============================================================
# 主流程
# ============================================================
def main():
    logger.info("=" * 60)
    logger.info("preprocess — EEG 预处理与质量控制")
    logger.info("=" * 60)

    # Step 1: 参与者筛选
    df_participants = select_paired_participants()

    all_channels = {}
    qc_records = []
    bad_channel_log = []
    window_count_log = []
    excluded = []

    # Step 2–6: 逐参与者预处理
    for idx, row in df_participants.iterrows():
        sub_id = row["participant_id"]
        group = row["group"]
        logger.info(f"\n[{idx+1}/{len(df_participants)}] {sub_id} ({group})")

        try:
            # 加载 + 预处理两个条件
            raw_rest = load_and_preprocess(sub_id, "rest")
            raw_walk = load_and_preprocess(sub_id, "walk")

            if raw_rest is None or raw_walk is None:
                logger.warning(f"  {sub_id} 缺少 EEG 文件, 跳过")
                excluded.append((sub_id, "missing_eeg"))
                continue

            # ICA
            raw_rest = apply_ica(raw_rest)
            raw_walk = apply_ica(raw_walk)

            # 坏通道检测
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

            # === P1 修复: 先统一通道顺序, 再分割窗口 ===
            # 以 rest 通道顺序为基准取 rest∩walk 交集, 并强制 walk 重排到同一顺序,
            # 确保 (a) 两个条件的窗口数组通道轴顺序完全一致;
            #      (b) meta["channels"] 与数据轴顺序严格对应 (不再依赖字母序)。
            walk_set = set(raw_walk.ch_names)
            common_chs = [ch for ch in raw_rest.ch_names if ch in walk_set]
            if not common_chs:
                logger.warning(f"  {sub_id} rest/walk 无共同通道, 排除")
                excluded.append((sub_id, "no_common_channels"))
                continue
            raw_rest.pick_channels(common_chs)
            raw_walk.pick_channels(common_chs)
            raw_walk.reorder_channels(common_chs)
            all_channels[sub_id] = list(common_chs)

            # 窗口分割 + 质控 (通道轴顺序已固定为 common_chs)
            win_rest = segment_and_qc(raw_rest, "rest")
            win_walk = segment_and_qc(raw_walk, "walk")

            # 检查是否有足够的窗口
            if len(win_rest) == 0 or len(win_walk) == 0:
                logger.warning(f"  {sub_id} 窗口不足 (rest={len(win_rest)}, walk={len(win_walk)}), 排除")
                excluded.append((sub_id, "insufficient_windows"))
                continue

            # 记录窗口数
            window_count_log.append({
                "participant_id": sub_id, "group": group,
                "n_rest_windows": len(win_rest), "n_walk_windows": len(win_walk),
                "n_channels": len(common_chs),
            })

            # 保存缓存
            cache_dir = CACHE_DIR / sub_id
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez(str(cache_dir / f"{sub_id}_rest.npz"), data=win_rest)
            np.savez(str(cache_dir / f"{sub_id}_walk.npz"), data=win_walk)
            meta = {
                "participant_id": sub_id,
                "group": group,
                # 关键: common_chs 即数据轴真实顺序 (先 pick_channels/reorder 再分割窗口),
                # 保证 meta["channels"] 与 npz 的通道轴严格一一对应。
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
            logger.error(f"  {sub_id} 处理失败: {e}", exc_info=True)
            excluded.append((sub_id, str(e)))

    # Step 7: 定义目标 montage
    target_chs = define_target_montage(all_channels)
    pd.DataFrame({"channel": target_chs, "order": range(len(target_chs))}) \
      .to_csv(str(CLEAN_DATA_DIR / "target_montage.tsv"), sep="\t", index=False)
    logger.info(f"目标 montage 保存至 {CLEAN_DATA_DIR / 'target_montage.tsv'}")

    # 保存清洗后的参与者表
    ok_subs = [r["participant_id"] for r in qc_records]
    df_clean = df_participants[df_participants["participant_id"].isin(ok_subs)].reset_index(drop=True)
    df_clean.to_csv(str(CLEAN_DATA_DIR / "participants_clean.tsv"), sep="\t", index=False)
    logger.info(f"清洗后参与者: {len(df_clean)} 人 "
                f"(HC={sum(df_clean['group']=='HC')}, PD={sum(df_clean['group']=='PD')})")

    # 保存质控报告
    if window_count_log:
        pd.DataFrame(window_count_log).to_csv(
            str(QC_DIR / "window_counts.tsv"), sep="\t", index=False)
    if bad_channel_log:
        pd.DataFrame(bad_channel_log).to_csv(
            str(QC_DIR / "bad_channels.tsv"), sep="\t", index=False)

    qc_summary = (f"# 质控报告\n\n"
                  f"- 原始参与者: {len(df_participants)}\n"
                  f"- 最终参与者: {len(df_clean)} (HC={sum(df_clean['group']=='HC')}, "
                  f"PD={sum(df_clean['group']=='PD')})\n"
                  f"- 排除: {len(excluded)}\n"
                  f"- 目标通道数: {len(target_chs)}\n"
                  f"- 排除详情: {excluded}\n")
    with open(QC_DIR / "qc_summary.md", "w", encoding="utf-8") as f:
        f.write(qc_summary)

    logger.info(f"质控报告保存至 {QC_DIR}")
    logger.info("preprocess 完成。")


if __name__ == "__main__":
    main()
