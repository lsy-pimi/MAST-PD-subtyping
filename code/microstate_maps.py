"""
microstate_maps.py — 为微状态分析准备窗口级数据

对每个被试、每个条件：
  1. 读清洗后的窗口 EEG (n_win, 60 ch, 768 @128 Hz)
  2. 带通到 1–20 Hz（微状态分析的常用频带）
  3. 计算 GFP，在 GFP 峰值处提取地形图 maps（供 fold 内聚类用）
  4. 缓存下采样 + float32 的窗口数据（供 backfitting 用）

★ 与谱特征保持完全一致的处理方式：同样的窗口、同样的被试内平均，
  只换特征 —— 这样 2×2 对比才公平。

★ 防泄漏：本脚本**只做特征提取，不做聚类**。微状态模板在每个训练折内
  单独学习（见 28_），绝不预先在全体被试上聚类（Meng/Nobukawa 都是在
  pooled 数据上做的，那对组间比较是乐观的）。

用法:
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

TARGET_SF = 64          # 微状态典型持续 60–120 ms，64 Hz 足够
MAX_MAPS = 600          # 每被试每条件用于聚类的峰值地形图上限


def bandpass(x, sf, lo, hi, order=4):
    sos = butter(order, [lo / (sf / 2), hi / (sf / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, x, axis=-1)


# ---------- 通道补齐 ----------
_ALL60, _INFO = None, None


def init_montage():
    """统一的 60 通道顺序 + 标准蒙太奇（MNE）。"""
    global _ALL60, _INFO
    if _ALL60 is not None:
        return
    import mne
    df = pd.read_csv(str(CLEAN_DATA_DIR / "target_montage.tsv"), sep="\t")
    _ALL60 = df.sort_values("order")["channel"].tolist()
    _INFO = mne.create_info(_ALL60, sfreq=128, ch_types="eeg")
    _INFO.set_montage("standard_1005", on_missing="warn")


def complete_channels(X, avail):
    """把 (C_sub, W, T) 补到统一 60 通道；缺失通道用球面插值补齐。

    微状态分析要求地形图维度一致，而各被试被剔除的坏通道不同
    （87 人队列的全共同通道只有 6 个），所以必须补齐。
    插值权重与数据无关，故拼接窗口后一次性插值，代价很小。
    """
    import mne
    init_montage()
    W, C, T = X.shape            # 注意：窗口在前，形如 (W, C, T)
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
    """在 GFP 局部峰值处提取归一化地形图。"""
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
    M -= M.mean(axis=1, keepdims=True)                 # 确保平均参考
    nrm = np.linalg.norm(M, axis=1, keepdims=True)
    M = M / np.maximum(nrm, 1e-12)
    if len(M) > MAX_MAPS:                              # 均匀抽样，控制聚类规模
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
    logger.info(f"被试数 {len(pids)}")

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
                    X = complete_channels(X, avail)    # 补齐到统一 60 通道
                except Exception as e:
                    logger.warning(f"  {pid}/{cond} 补齐失败({e})，"
                                   f"X={X.shape} avail={len(avail)}，跳过")
                    continue
            # 1–20 Hz 带通（在原采样率上做，避免混叠后再滤波失真）
            Xf = bandpass(X, sf_in, lo, hi)
            # 下采样 128 -> 64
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
            logger.info(f"  {i}/{len(pids)}  已完成 {n_ok}")
    logger.info(f"\n完成：{n_ok} 名被试，缓存目录 {OUT}")


if __name__ == "__main__":
    import pandas as pd
    main()
