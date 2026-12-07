"""
features.py — 特征提取与交叉验证划分

输入:
    03_数据/清洗数据/PDEEG/participant_cache/   # 01 脚本输出的缓存
    03_数据/清洗数据/PDEEG/participants_clean.tsv
    03_数据/清洗数据/PDEEG/target_montage.tsv

输出:
    03_数据/清洗数据/PDEEG/cv_splits/            # 五折交叉验证分区
        ├── fold_0_train.tsv
        ├── fold_0_val.tsv
        ├── fold_0_test.tsv
        └── ... (fold_1 ~ fold_4)
    03_数据/清洗数据/PDEEG/features/            # 参与者级工程特征
        ├── features_rest.tsv
        ├── features_walk.tsv
        └── features_diff.tsv

日志:
    05_日志/features_<时间戳>.log

流程 (对应论文 Section 2.3, 2.5):
    1. 加载参与者缓存与目标 montage
    2. 对齐所有参与者到 60 通道目标 montage
    3. 五折分层参与者级交叉验证 (种子 42, 验证集 = 20%)
    4. 特征提取 (ML 模型输入):
       a. 频谱特征 (delta/theta/alpha/beta/gamma, 绝对+相对功率, theta/beta 比, alpha/beta 比)
       b. 非周期频谱描述子 (PSD 斜率, 偏移)
       c. 时域特征 (平均绝对幅度, 标准差, 峰峰值, 线长)
       d. 非线性复杂度 (排列熵, Lempel-Ziv 复杂度)
       e. 空间摘要 (全局 + 额/中央/顶/颞/枕区域)
       f. 三视图: rest, walk, diff (walk - rest)
    5. 参与者级聚合 (跨窗口均值)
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
# 区域分组定义 (国际 10-20 系统)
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

# 频段定义 (Hz)
BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
    "gamma": (30, 40),
}


# ============================================================
# 加载参与者缓存
# ============================================================
def load_participant_cache(sub_id: str, target_chs: list[str]) -> dict | None:
    """加载某参与者的预处理缓存，对齐到目标 montage。"""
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
        # 对齐到目标 montage
        ch_map = {ch: i for i, ch in enumerate(meta["channels"])}
        n_win, _, n_samp = data.shape
        aligned = np.zeros((n_win, len(target_chs), n_samp), dtype=data.dtype)
        for j, tch in enumerate(target_chs):
            if tch in ch_map:
                aligned[:, j, :] = data[:, ch_map[tch], :]
        result[cond] = aligned

    return result


# ============================================================
# 特征提取函数
# ============================================================
def to_microvolt(data: np.ndarray) -> np.ndarray:
    """EEG 幅度由伏特 (V) 转换为微伏 (µV)。

    P0 修复 (ML 基线塌陷 的治本措施):
    缓存数据单位是伏特 (实测 |x| 均值 ~7e-6, 即 7 µV)。若直接对 V 做 Welch
    估计, 绝对功率落在 ~1e-11 V² 量级, 会连带引发三个问题:
        1. 绝对功率列的跨被试尺度极小 (~1e-12), 被 RobustScaler 的 IQR
           放大 1e11~1e12 倍, 主导 L2 正则, 压制判别列 (ML 塌陷主因);
        2. 与相对功率分母的保护项 1e-10 同量级, 污染 rel_* 特征;
        3. 时域特征 (µV 语义下才有物理可读性) 数量级不直观。
    统一转为 µV 后, 绝对功率落在 ~1e-1 µV², 上述问题一并消除。
    """
    return np.asarray(data, dtype=np.float64) * 1e6



def extract_spectral_features(data: np.ndarray, sf: int) -> np.ndarray:
    """
    频谱特征: 各频段绝对/相对功率 + theta/beta 比 + alpha/beta 比。
    data: (n_ch, n_samp) — 单窗口, **单位须为 µV** (见 to_microvolt)
    返回: (n_ch, n_features)
    """
    from scipy.signal import welch
    n_ch, n_samp = data.shape
    feats = []

    for ch in range(n_ch):
        freqs, psd = welch(data[ch], fs=sf, nperseg=min(256, n_samp))
        band_powers = {}
        # P0 修复: 保护项由 1e-10 降为 1e-12。
        # 原 1e-10 与 µV² 单位下的真实频带功率同量级, 会污染相对功率的分母
        # (旧版数据以 V 为单位时, 真实功率仅 ~1e-11, 被 +1e-10 抬高 10 倍以上,
        #  导致 rel_* 被系统性压缩)。改用 µV 后真实功率 ~1e-1, 1e-12 纯为防除零。
        total_power = np.sum(psd[(freqs >= 0.5) & (freqs <= 40)]) + 1e-12

        for band, (flo, fhi) in BANDS.items():
            mask = (freqs >= flo) & (freqs < fhi)
            bp = np.sum(psd[mask])
            band_powers[band] = bp

        # 绝对功率 (µV²)
        abs_feats = [band_powers[b] for b in BANDS]
        # 相对功率
        rel_feats = [band_powers[b] / total_power for b in BANDS]
        # 频谱比
        tb_ratio = band_powers["theta"] / (band_powers["beta"] + 1e-12)
        ab_ratio = band_powers["alpha"] / (band_powers["beta"] + 1e-12)

        feats.append(abs_feats + rel_feats + [tb_ratio, ab_ratio])

    return np.array(feats)  # (n_ch, 12)


def extract_aperiodic_features(data: np.ndarray, sf: int) -> np.ndarray:
    """非周期特征: PSD 斜率 + 偏移 (log-log 线性拟合)。"""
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
    """时域特征: 均绝幅、标准差、峰峰值、线长。"""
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
    """非线性复杂度: 排列熵 + Lempel-Ziv 复杂度。"""
    n_ch, n_samp = data.shape
    feats = []

    for ch in range(n_ch):
        sig = data[ch]
        # 排列熵 (order=3, delay=1)
        pe = _permutation_entropy(sig, order=3, delay=1, normalize=True)
        # Lempel-Ziv 复杂度 (二值化)
        lz = _lempel_ziv_complexity(sig)
        feats.append([pe, lz])
    return np.array(feats)  # (n_ch, 2)


def _permutation_entropy(sig, order=3, delay=1, normalize=True):
    """排列熵。"""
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
    """Lempel-Ziv 复杂度 (基于二值化信号, LZ76)。"""
    binary = (sig > np.median(sig)).astype(int)
    s = "".join(binary.astype(str))
    n = len(s)
    if n == 0:
        return 0.0

    # 统计新出现的子串个数 (经典 LZ76 的等价实现, 天然带越界保护)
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

    # 归一化
    import math
    return c * math.log2(n) / n if n > 1 else 0.0


def extract_spatial_summary(channel_feats: np.ndarray, ch_names: list[str]) -> np.ndarray:
    """
    将通道级特征聚合为全局 + 5 个区域摘要。
    channel_feats: (n_ch, n_feat_per_ch)
    返回: (n_feat_per_ch * 6,) — 全局 + 5 区域均值
    """
    n_feat = channel_feats.shape[1]
    summaries = []

    # 全局均值
    summaries.append(np.mean(channel_feats, axis=0))  # (n_feat,)

    # 区域均值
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
    对一个参与者的所有窗口提取完整特征，然后聚合到参与者级。
    windows: (n_win, n_ch, n_samp)
    返回: 参与者级特征向量 (1D)
    """
    all_window_feats = []
    for w in range(windows.shape[0]):
        data = windows[w]  # (n_ch, n_samp)

        spec = extract_spectral_features(data, sf)       # (n_ch, 12)
        aperiodic = extract_aperiodic_features(data, sf)  # (n_ch, 2)
        time_f = extract_time_features(data)              # (n_ch, 4)
        complexity = extract_complexity_features(data)    # (n_ch, 2)

        # 通道级拼接
        ch_feats = np.concatenate([spec, aperiodic, time_f, complexity], axis=1)  # (n_ch, 20)
        # 空间摘要 (全局 + 5 区域) → (20*6=120,)
        spatial = extract_spatial_summary(ch_feats, ch_names)
        all_window_feats.append(spatial)

    # 参与者级聚合: 跨窗口均值
    return np.mean(all_window_feats, axis=0)  # (120,)


# ============================================================
# 交叉验证划分
# ============================================================
def create_cv_splits(df_participants: pd.DataFrame):
    """
    五折分层参与者级交叉验证 (种子 42)。
    每折: ~20% 为测试集, 剩余中 ~20% 为验证集。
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

        # 内部再分验证集 (20%)
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, test_size=CV["val_ratio"],
                                     random_state=CV["random_seed"] + fold)
        train_idx_inner, val_idx_inner = next(sss.split(train_val_subs, train_val_labels))

        train_subs = train_val_subs[train_idx_inner]
        val_subs = train_val_subs[val_idx_inner]
        test_subs = sub_ids[test_idx]

        # 保存分区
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
# 主流程
# ============================================================
def main():
    logger.info("=" * 60)
    logger.info("features — 特征提取与交叉验证划分")
    logger.info("=" * 60)

    # 加载参与者表与目标 montage
    df_clean = pd.read_csv(str(CLEAN_DATA_DIR / "participants_clean.tsv"), sep="\t")
    target_df = pd.read_csv(str(CLEAN_DATA_DIR / "target_montage.tsv"), sep="\t")
    target_chs = target_df["channel"].tolist()
    logger.info(f"参与者: {len(df_clean)} 人, 目标通道: {len(target_chs)}")

    # 创建交叉验证分区
    logger.info("\n--- 创建五折交叉验证分区 ---")
    fold_info = create_cv_splits(df_clean)

    # 特征提取
    logger.info("\n--- 参与者级特征提取 ---")
    sf = PREPROCESS["sf_target"]
    feat_rest_all = []
    feat_walk_all = []
    feat_diff_all = []
    sub_ids_ok = []

    for idx, row in df_clean.iterrows():
        sub_id = row["participant_id"]
        if idx % 20 == 0:
            logger.info(f"  特征提取进度: {idx}/{len(df_clean)}")

        cache = load_participant_cache(sub_id, target_chs)
        if cache is None:
            logger.warning(f"  {sub_id} 缓存缺失, 跳过")
            continue

        # 单位统一为 µV (P0: 见 to_microvolt 说明)
        rest_wins = to_microvolt(cache["rest"])   # (n_win, n_ch, n_samp)
        walk_wins = to_microvolt(cache["walk"])

        # 提取三视图特征
        f_rest = extract_all_features(rest_wins, target_chs, sf)
        f_walk = extract_all_features(walk_wins, target_chs, sf)
        f_diff = f_walk - f_rest

        feat_rest_all.append(f_rest)
        feat_walk_all.append(f_walk)
        feat_diff_all.append(f_diff)
        sub_ids_ok.append(sub_id)

    # 保存特征矩阵
    feat_rest_df = pd.DataFrame(np.array(feat_rest_all))
    feat_rest_df.insert(0, "participant_id", sub_ids_ok)
    feat_rest_df.to_csv(str(FEATURES_DIR / "features_rest.tsv"), sep="\t", index=False)

    feat_walk_df = pd.DataFrame(np.array(feat_walk_all))
    feat_walk_df.insert(0, "participant_id", sub_ids_ok)
    feat_walk_df.to_csv(str(FEATURES_DIR / "features_walk.tsv"), sep="\t", index=False)

    feat_diff_df = pd.DataFrame(np.array(feat_diff_all))
    feat_diff_df.insert(0, "participant_id", sub_ids_ok)
    feat_diff_df.to_csv(str(FEATURES_DIR / "features_diff.tsv"), sep="\t", index=False)

    logger.info(f"特征矩阵: rest {feat_rest_df.shape}, walk {feat_walk_df.shape}, "
                f"diff {feat_diff_df.shape}")
    logger.info(f"特征保存至 {FEATURES_DIR}")
    logger.info("features 完成。")


if __name__ == "__main__":
    main()
