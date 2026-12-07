"""
config.py — NeuroAtten-PD 复现项目共享配置

论文: Attention-Guided Rest-Walk EEG Modeling for Parkinson's Disease
      Classification Using CNN Features and Transformer Encoding
期刊: Appl. Sci. 2026, 16, 8376
"""
import os
from pathlib import Path

# ============================================================
# 路径配置
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ============================================================
# 实验隔离开关 (2026-10-07 新增)
# ============================================================
# 背景: baseline = 2026-09-11 那一轮全量复现的产物, 保存在原始目录下
#       (03_数据/清洗数据/ds00007526 与 06_结果), 必须完整保留才能做 A/B 对照。
#
# 规则: 需要**落盘**的目录按 RUN_TAG 加后缀; 只读目录不加。
#   RUN_TAG = "" / "baseline" / "original" -> 用原始目录 (读写 baseline 产物)
#   RUN_TAG = "nomuscle"                   -> 读写 *_nomuscle 目录
#
# 要看 baseline 结果就把 RUN_TAG 改成 "baseline";
# 跑修复后的新管线就用当前值。两者互不覆盖。
RUN_TAG = "nomuscle"


def _isolated(p: Path) -> Path:
    """给落盘目录加实验标签后缀。"""
    if RUN_TAG in (None, "", "baseline", "original"):
        return p
    return p.with_name(f"{p.name}_{RUN_TAG}")


# --- 只读 (不隔离) ---
RAW_DATA_DIR   = PROJECT_ROOT / "data" / "raw" / "ds00007526"
CODE_DIR       = PROJECT_ROOT / "code"
LOG_DIR        = PROJECT_ROOT / "logs"          # 文件名带时间戳, 无需隔离

# --- 落盘 (隔离) ---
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
# MultimodalFoG 数据集 (窗口级 FOG/Non-FOG 二分类) 独立配置
# ============================================================
# 设计: 与 PDEEG 完全隔离, 输出落在 03_数据/清洗数据/MultimodalFoG 与
#       06_结果/MultimodalFoG, 绝不复用/覆盖 PDEEG 的目录与结果。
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

FOG_TF_DIR      = FOG_CLEAN_DATA_DIR / "timefreq"      # 时频图张量
FOG_CNN_MODEL_DIR = FOG_RESULT_DIR / "cnn_models"      # 2D CNN 权重
FOG_CNN_METRICS_DIR = FOG_RESULT_DIR / "cnn_metrics"
FOG_CNN_PRED_DIR = FOG_RESULT_DIR / "cnn_predictions"

FOG_SLIDE_DIR   = FOG_CLEAN_DATA_DIR / "sliding_cache"  # 滑窗重叠增强缓存
FOG_SLIDE_RESULT_DIR = FOG_RESULT_DIR / "sliding"        # 滑窗增强实验结果

FOG_PERSUBJ_DIR = FOG_RESULT_DIR / "per_subject"        # 个体内(per-subject)验证结果

# ============================================================
# 纯 EEG 实验 (对齐论文2026 Self-EEGNet: 仅 25 通道 EEG, 无 EMG/IMU)
# ============================================================
FOG_EEGONLY_DIR = FOG_RESULT_DIR / "eeg_only"           # 纯EEG实验输出
FOG_EEGONLY_MODEL_DIR = FOG_EEGONLY_DIR / "models"
FOG_EEGONLY_METRICS_DIR = FOG_EEGONLY_DIR / "metrics"
FOG_EEGONLY_PRED_DIR = FOG_EEGONLY_DIR / "predictions"

# 论文2026 EEG 专项配置 (Self-EEGNet, 见其 2.1/2.5 节)
FOG_EEGONLY = {
    "sf_target":        256,          # 论文重采样到 256 Hz
    "window_sec":       3.0,          # 3s 非重叠
    "minmax_range":     (-1.0, 1.0),  # min-max 归一化 [-1,1]
    "n_channels":       25,           # 25-channel EEG
    "samples_256":      768,          # 256 Hz × 3 s
    "mrmr_features":    64,           # 4775 → MRMR 选 64 维
    "self_onn_q":       3,            # Self-ONN 阶数 q=3
    "fog_min_sec":      5.0,
    "excluded_patients": ["002", "005"],
    "used_patients": ["001", "003", "004", "006", "007", "008",
                      "009", "010", "011", "012"],
}

# ============================================================
# 窗口采样上限 (对齐论文配置)
# ============================================================
# 论文2022/2026 使用全部 33,195 窗口; 本文此前为控制计算量, 设每患者上限 120。
# 设为 None 表示 **使用全部窗口** (与论文口径一致)。
# 该值被 11_/12_/14_/17_/18_/21_ 等脚本统一读取 (均引用
# train_mod.MAX_WINDOWS_PER_PATIENT), 修改此处即可全局生效。
FOG_MAX_WINDOWS_PER_PATIENT = None

for d in [FOG_CLEAN_DATA_DIR, FOG_CACHE_DIR, FOG_FEATURES_DIR, FOG_CV_SPLITS_DIR,
          FOG_QC_DIR, FOG_RESULT_DIR, FOG_MODEL_DIR, FOG_METRICS_DIR,
          FOG_FIGURES_DIR, FOG_PRED_DIR, FOG_TF_DIR, FOG_CNN_MODEL_DIR,
          FOG_CNN_METRICS_DIR, FOG_CNN_PRED_DIR, FOG_SLIDE_DIR,
          FOG_SLIDE_RESULT_DIR, FOG_PERSUBJ_DIR, FOG_EEGONLY_DIR,
          FOG_EEGONLY_MODEL_DIR, FOG_EEGONLY_METRICS_DIR,
          FOG_EEGONLY_PRED_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# MultimodalFoG 预处理参数 (见 02_文献与变量/MultimodalFoG数据需求.md)
FOG_PREPROCESS = {
    "sf_original":   500,      # 原始采样率 Hz
    "sf_target":     250,      # 重采样目标 Hz (论文另处提及 256Hz, 数据实测 500→250)
    "eeg_bandpass":  (0.5, 40.0),
    "eeg_notch":     50.0,     # 工频干扰
    "emg_bandpass":  (20.0, 200.0),
    "imu_lowpass":   20.0,
    "window_sec":    3.0,      # 3 秒非重叠窗口
    "samples_per_window": 750,  # 250 Hz × 3 s
    "fog_min_sec":   5.0,      # FOG 事件最短持续时间 (≥5s)
    "excluded_patients": ["002", "005"],  # FOG 片段 < 5s
    "used_patients": ["001", "003", "004", "006", "007", "008",
                      "009", "010", "011", "012"],
    # 列映射 (61 列, 逗号分隔)
    "eeg_cols": list(range(2, 27)),        # 25 通道
    "emg_cols": [27, 28, 30, 31],          # 4 通道 (跳过 col29=EOG)
    "imu_cols": [53, 54, 55],              # 3 通道 (Arm ACC)
    "label_col": 60,
}

FOG_EEG_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "Fz", "Cz", "Pz", "FC1", "FC2", "CP1", "CP2",
    "FC5", "FC6", "CP5", "CP6", "TP9", "TP10",
]

# ============================================================
# 时频图 (方案 A: 2D CNN) 参数
# ============================================================
# 设计: 每个窗口 → STFT 频谱图 (C, n_freq, n_time), 作为 2D 图像输入 CNN。
#       FOG 在频谱图上有可见的运动伪迹爆发纹理, 是 FOG 检测 SOTA 的主流做法。
FOG_TF = {
    "sf":              250,      # 采样率 Hz (与清洗一致)
    "nperseg":         64,       # STFT 窗长 (0.256s)
    "noverlap":        48,       # 重叠 (75%)
    "fmax":            40.0,     # EEG 上限频率 Hz
    "n_freq_bins":     32,       # 频率轴下采样到 32 bin
    "n_time_bins":     32,       # 时间轴下采样到 32 bin → 32×32 图
    "log_scale":       True,     # 对数功率 (dB)
    "modalities": {              # 各模态参数
        "EEG": {"fmax": 40.0},
        "EMG": {"fmax": 120.0},
        "IMU": {"fmax": 20.0},
    },
}

# 时频图 2D CNN 参数
FOG_CNN = {
    "in_channels":  25,          # EEG 25 通道 (每通道一张时频图)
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
# 滑窗重叠增强 (数据增强) 参数
# ============================================================
# 设计: 3s 窗口 + 0.5s 步长 = 重叠 83%, 窗口数约为原来的 6 倍。
#       仅在 **训练集** 使用重叠窗口, 验证/测试保持原非重叠窗口,
#       以避免评估泄漏 (重叠窗口会人为抬高测试集相似度)。
FOG_SLIDING = {
    "window_sec":    3.0,      # 窗口长度 (与基线一致)
    "stride_sec":    0.5,      # 步长 → 3.0/0.5 = 6 倍窗口
    "window_samples": 750,     # 3.0s @250Hz
    "stride_samples": 125,     # 0.5s @250Hz
    "apply_to":      "train",  # 仅训练集应用 ('train' | 'all')
}

# ============================================================
# 预处理参数 (论文 Table 2)
# ============================================================
PREPROCESS = {
    "sf_original":    250,       # 原始采样率 Hz
    "sf_target":      128,       # 重采样目标 Hz
    "notch_freq":     50,        # 陷波频率 Hz
    "bandpass_low":   0.5,       # 带通低截止 Hz
    "bandpass_high":  40.0,      # 带通高截止 Hz
    "reference":      "average", # 参考
    "ica_explained_variance": 0.99,
    "ica_max_iter":          800,
    "ica_tol":              0.001,
    "ica_n_components":       15,     # ICA 成分数上限
    "ica_method":           "fastica", # ICA 算法
    "ica_eog_threshold":     3.0,     # find_bads_eog 的 z-score 阈值
    # 2026-10-07 关闭。理由见 07_复现报告/管线审计与三分类扩展方案.md 第 3 节:
    # MNE 的 find_bads_muscle 依赖高频功率, 而本管线数据已经 0.5-40 Hz 低通 +
    # 128 Hz 重采样, 检测前提不成立 -> 单次能圈定 15 个成分里的 5~15 个。
    # 叠加 preprocess.py 里 "sorted(exclude)[:max_exclude]" 按**成分索引**截断,
    # 被删掉的恰是 FastICA 方差最大的主成分 (176/266 条记录撞上限删满 3 个)。
    # 论文 Section 2.2 只提眼电成分与"统计极端源", 从未提肌电检测。
    "ica_use_muscle":        False,   # 是否用 find_bads_muscle 检测肌电成分
    "ica_max_exclude_frac":  0.20,    # 单条记录最多去除的成分比例 (保守)
    "window_sec":     6.0,       # 窗口长度 s
    "step_sec":       3.0,       # 步长 s
    "samples_per_window": 768,   # 128 Hz × 6 s
    "rest_peak_thresh_uv":  500,   # 静息态峰幅度阈值 µV
    "walk_peak_thresh_uv": 1200,  # 行走态峰幅度阈值 µV
    "adaptive_cap_uv":      2500,  # 自适应恢复上限 µV
    "target_channel_ratio": 0.90,  # 目标 montage 可用性阈值
    "target_n_channels":    60,    # 目标通道数 (须与模型输入通道数一致)
}

# ============================================================
# 交叉验证参数
# ============================================================
CV = {
    "n_folds":       5,
    "random_seed":   42,
    "val_ratio":     0.20,  # 验证集占训练+验证的比例
    "threshold_grid": [round(0.05 + 0.01 * i, 2) for i in range(91)],  # 0.05–0.95
    "min_specificity": 0.50,

    # --- 全局阈值搜索口径 (05_测试环节, A2'') ---
    # space: "logit" | "prob"
    #   "logit": 在去饱和空间搜索。sigmoid 饱和时 (如 SCTD-Net 75% 分数
    #            > 0.999) prob 域候选点不可分辨, 阈值会被推到分布右端缝隙
    #            (th=0.994 / Spe=1.0 / Sen=0.52 的退化解)。
    # criterion: "gmean" | "ba" | "youden" | "f1" | "fbeta"
    #   "gmean" = sqrt(Se·Sp): 默认。极端不平衡 (HC=23/PD=106) 下 BA 的
    #            退化解与可用解可同分 (实测 SCTD-Net 两者 BA 均 0.759,
    #            但 Se/Sp 由 0.52/1.00 变为 0.74/0.78), gmean 可排除退化解。
    #   "ba"   : 旧口径, 保留作对照 (写入 *_legacy 列)。
    "threshold_space":     "logit",
    "threshold_criterion": "gmean",
    "threshold_fbeta":     1.0,
}

# ============================================================
# 训练参数
# ============================================================
TRAIN = {
    "epochs":            100,
    "batch_size":        64,
    "lr":                1e-4,
    "weight_decay":      3e-4,
    "pos_weight":        1.0,  # 实际使用动态计算值 n_hc/n_pd, 此为后备默认
    "max_windows_per_participant": 60,
    "n_ensemble":        3,
    "patience":          15,     # early stopping
    "grad_clip":         1.0,
    "dropout_conv":      0.25,
    "dropout_transformer": 0.10,
    "dropout_cls":       0.30,
    "verbose":           True,
    "print_every":       5,      # 每 N 个 batch 打印一次
}

# ============================================================
# NeuroAtten-PD 模型参数
# ============================================================
NEUROATTEN = {
    "n_channels":     60,
    "n_samples":      768,
    "conv_filters":   [32, 64, 128],
    "conv_kernels":   [7, 5, 3],
    "conv_pool":      [4, 4, 4],
    "latent_dim":     128,       # d
    "se_reduction":   8,         # SE 降维比
    "n_heads":        4,
    "n_transformer_layers": 2,
    "ffn_dim":        256,
    "n_classes":      1,        # 二分类 (sigmoid)
}

# ============================================================
# 基线 DL 模型参数
# ============================================================
DL_BASELINES = {
    "n_channels":  60,
    "n_samples":   768,
    "n_classes":   1,
}

# ============================================================
# 基线 ML 模型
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
# 设备
# ============================================================
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 日志工具
# ============================================================
import logging
from datetime import datetime

def setup_logger(name: str, log_dir: Path = LOG_DIR) -> logging.Logger:
    """为每个脚本创建独立的日志记录器。"""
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
    logger.info(f"日志文件: {log_file}")
    logger.info(f"设备: {DEVICE}")
    return logger
