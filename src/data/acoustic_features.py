"""手工声学特征：停顿 / 语速 / F0 稳定性 / 能量稳定性 / 频谱包络。

为什么需要这一层
----------------
wav2vec2 整段均值池化把时间轴压平，恰好丢掉了认知下降最典型的三类信号：

    停顿增多（长停顿比例↑、停顿时长分布右移）
    语速变慢（articulation rate↓ 10–20%）
    发声不稳（F0 抖动 jitter↑、能量抖动 shimmer↑）

这三类在临床文献里是最稳的 acoustic markers，而且**不需要额外标注**——
从波形本身就能算，比让模型自己从 768 维里猜要可靠得多。

设计约束
--------
- 纯 CPU；单文件 O(时长)，F0 用 yin（比 pyin 快 10× 以上，够用）
- 短音频（<1s）、全静音、无转录都能跑，缺的量返回 NaN，由训练侧 impute
- 每个特征都有明确物理含义，便于后面做特征重要性（哪一维真的在起作用）
- 波形先做峰值归一化：录音增益是设备差异，不是认知差异，必须消掉
"""
import re

import numpy as np

FEATURE_NAMES = [
    # 时长与总体节奏
    "dur_total", "speech_ratio", "pause_ratio",
    # 停顿（最核心）
    "n_pauses", "pause_rate_per_min", "pause_mean", "pause_median", "pause_max",
    "pause_std", "n_long_pauses", "long_pause_ratio", "n_very_long_pauses",
    # 发声段
    "n_segments", "seg_rate_per_min", "seg_mean", "seg_std", "seg_max",
    "onset_latency", "trailing_silence",
    # 语速（依赖转录；无转录为 NaN）
    "n_units", "articulation_rate", "overall_rate",
    # 基频
    "f0_mean", "f0_std", "f0_range", "f0_iqr", "jitter_local", "f0_slope",
    # 能量
    "rms_std_db", "rms_cv", "shimmer_local",
]
FEATURE_NAMES += [f"mfcc{i}_mean" for i in range(1, 14)]
FEATURE_NAMES += [f"mfcc{i}_std" for i in range(1, 14)]
FEATURE_NAMES += ["centroid_mean", "centroid_std", "zcr_mean", "zcr_std"]


def _count_units(text):
    """说出的"单位"数：中文数汉字，英文数单词。用于算语速。"""
    if not text or not str(text).strip():
        return np.nan
    t = str(text)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
    if cjk >= 3:
        return float(cjk)
    words = re.findall(r"[A-Za-z][A-Za-z']*", t)
    return float(len(words)) if words else np.nan


def _runs(mask):
    """布尔序列 -> [(start, end_exclusive), ...]"""
    if mask.size == 0:
        return []
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _merge_runs(runs, min_gap):
    """把间隔小于 min_gap 帧的相邻发声段合并（短空隙不算停顿）。"""
    out = []
    for s, e in runs:
        if out and s - out[-1][1] < min_gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def _vad(y, sr, mode="relative", delta_db=8.0):
    """能量 VAD。返回 (voiced_mask, hop_seconds, db)。

    mode:
      "relative"  —— 默认。阈值 = p10 + clip(0.35·(p95−p10), 5, 12) dB。
                     在 SNR 差异巨大的语料上稳定（见下方注释），但对"底噪被抬高"敏感：
                     加噪声 → p10 上移、动态范围变小 → 阈值相对上移 → 更多帧判成停顿。
      "floor"     —— 阈值 = p10 + delta_db（固定抬升量）。底噪和阈值一起平移，
                     因此对录音增益/噪声更稳健，代价是对"整体动态范围很窄"的录音可能偏松。
      "absolute"  —— 阈值 = delta_db 当作绝对 dBFS（如 -35）。

    三种口径都保留，是为了能把"特征定义"和"数据"分开检验（README C36 的成因）。
    """
    import librosa

    frame_length = int(0.025 * sr)
    hop = int(0.010 * sr)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop,
                              center=True)[0]
    db = 20.0 * np.log10(rms + 1e-10)
    p10 = float(np.percentile(db, 10))
    p95 = float(np.percentile(db, 95))
    # 阈值按**本文件自身动态范围**取 35%，并夹在 [5,12] dB。
    # 固定 dB 阈值在不同录音条件下会系统性误判：TJU-AD 的 SNR 从 22 dB 到 71 dB
    # 都有，用 peak-32dB 这种绝对规则会把安静录音整条判成静音（实测 speech_ratio
    # 从 0.47 掉到 0.10）。相对规则在同批数据上稳定落在 0.2~0.8。
    rng = p95 - p10
    if mode == "relative":
        thr = p10 + float(np.clip(0.35 * rng, 5.0, 12.0))
    elif mode == "floor":
        thr = p10 + float(delta_db)
    elif mode == "absolute":
        thr = float(delta_db)
    else:
        raise ValueError(f"未知 vad mode: {mode}")
    voiced = db > thr
    if voiced.size >= 5:  # 中值滤波去毛刺（50ms 窗）
        from scipy.ndimage import median_filter
        voiced = median_filter(voiced.astype(np.uint8), size=5).astype(bool)
    return voiced, hop / sr, db


def _safe(fn, default=np.nan):
    try:
        v = fn()
        return float(v) if np.isfinite(v) else default
    except Exception:
        return default


def extract_one(path, transcript=None, sr=16000, vad_mode="relative", delta_db=8.0):
    """单文件 -> 长度固定的特征向量（顺序与 FEATURE_NAMES 一致）。"""
    import librosa

    y, _ = librosa.load(path, sr=sr, mono=True)
    dur = len(y) / sr
    if dur < 0.3:  # 录音截断/空文件
        return np.full(len(FEATURE_NAMES), np.nan)

    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y * (0.99 / peak)  # 消掉录音增益差异

    voiced, hop_s, db = _vad(y, sr, mode=vad_mode, delta_db=delta_db)
    n_frames = voiced.size
    frame_s = hop_s

    runs = _runs(voiced)
    # 丢掉 <80ms 的碎片；合并 <150ms 的空隙 —— 之后剩下的空隙统一定义为"停顿"
    # （150ms 是语音学里区分塞音闭塞与真实停顿的常用下界）
    runs = [(s, e) for s, e in runs if (e - s) * frame_s >= 0.08]
    runs = _merge_runs(runs, int(0.15 / frame_s))

    f = {}
    f["dur_total"] = dur
    speech_s = sum((e - s) * frame_s for s, e in runs)
    f["speech_ratio"] = speech_s / dur

    # ---- 停顿：只统计内部空隙（首尾静音单独记）----
    pauses = []
    for (s0, e0), (s1, e1) in zip(runs, runs[1:]):
        pauses.append((s1 - e0) * frame_s)
    pauses = np.asarray(pauses, dtype=float)
    f["pause_ratio"] = float(pauses.sum() / dur) if pauses.size else 0.0
    f["n_pauses"] = float(pauses.size)
    f["pause_rate_per_min"] = float(pauses.size / (dur / 60.0))
    for k, fn in (("pause_mean", np.mean), ("pause_median", np.median),
                  ("pause_max", np.max), ("pause_std", np.std)):
        f[k] = float(fn(pauses)) if pauses.size else 0.0
    long_p = pauses[pauses >= 1.0] if pauses.size else np.array([])
    f["n_long_pauses"] = float(long_p.size)
    f["long_pause_ratio"] = float(sum(pauses >= 1.0) / pauses.size) if pauses.size else 0.0
    f["n_very_long_pauses"] = float(np.sum(pauses >= 2.0)) if pauses.size else 0.0

    # ---- 发声段 ----
    segs = np.array([(e - s) * frame_s for s, e in runs], dtype=float)
    f["n_segments"] = float(segs.size)
    f["seg_rate_per_min"] = float(segs.size / (dur / 60.0))
    f["seg_mean"] = float(segs.mean()) if segs.size else np.nan
    f["seg_std"] = float(segs.std()) if segs.size else np.nan
    f["seg_max"] = float(segs.max()) if segs.size else np.nan
    f["onset_latency"] = float(runs[0][0] * frame_s) if runs else dur
    f["trailing_silence"] = float((n_frames - runs[-1][1]) * frame_s) if runs else dur

    # ---- 语速 ----
    units = _count_units(transcript)
    f["n_units"] = units
    f["articulation_rate"] = units / speech_s if (units == units and speech_s > 0.5) else np.nan
    f["overall_rate"] = units / dur if (units == units and dur > 0.5) else np.nan

    # ---- 基频（yin，只取有声帧）----
    hop = int(0.010 * sr)
    try:
        f0 = librosa.yin(y, fmin=60, fmax=400, sr=sr,
                         frame_length=1024, hop_length=hop)
    except Exception:
        f0 = np.full(n_frames, np.nan)
    if f0.size != n_frames:
        m = min(f0.size, n_frames)
        f0 = f0[:m]
    fv = f0[voiced[:f0.size]] if f0.size else np.array([])
    fv = fv[np.isfinite(fv) & (fv > 0)]
    if fv.size >= 5:
        f["f0_mean"] = float(np.mean(fv))
        f["f0_std"] = float(np.std(fv))
        f["f0_range"] = float(np.percentile(fv, 95) - np.percentile(fv, 5))
        f["f0_iqr"] = float(np.percentile(fv, 75) - np.percentile(fv, 25))
        # 帧间 jitter 代理：相邻有声帧周期相对变化
        f["jitter_local"] = float(np.mean(np.abs(np.diff(fv)) / np.maximum(fv[:-1], 1e-6)))
        f["f0_slope"] = float(np.mean(np.abs(np.diff(fv))))
    else:
        for k in ("f0_mean", "f0_std", "f0_range", "f0_iqr", "jitter_local", "f0_slope"):
            f[k] = np.nan

    # ---- 能量稳定性（增益已消，只看波动）----
    vdb = db[voiced[:db.size]] if db.size else np.array([])
    if vdb.size >= 5:
        f["rms_std_db"] = float(np.std(vdb))
        f["rms_cv"] = float(np.std(vdb) / (abs(np.mean(vdb)) + 1e-6))
        lin = 10.0 ** (vdb / 20.0)
        f["shimmer_local"] = float(np.mean(np.abs(np.diff(lin))) / (np.mean(lin) + 1e-9))
    else:
        f["rms_std_db"] = f["rms_cv"] = f["shimmer_local"] = np.nan

    # ---- 频谱包络 ----
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop)
    if voiced.size:
        mfcc_v = mfcc[:, :voiced.size][:, voiced[:mfcc.shape[1]]]
    else:
        mfcc_v = mfcc
    if mfcc_v.shape[1] >= 5:
        for i in range(13):
            f[f"mfcc{i + 1}_mean"] = float(np.mean(mfcc_v[i]))
            f[f"mfcc{i + 1}_std"] = float(np.std(mfcc_v[i]))
    else:
        for i in range(13):
            f[f"mfcc{i + 1}_mean"] = f[f"mfcc{i + 1}_std"] = np.nan

    cen = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=int(0.025 * sr),
                                             hop_length=hop)[0]
    f["centroid_mean"] = float(np.mean(cen))
    f["centroid_std"] = float(np.std(cen))
    f["zcr_mean"] = float(np.mean(zcr))
    f["zcr_std"] = float(np.std(zcr))

    return np.array([f.get(k, np.nan) for k in FEATURE_NAMES], dtype=float)


def extract_temporal_features(records, sr=16000, verbose=True,
                              vad_mode="relative", delta_db=8.0):
    """批量提取。返回 (X, names)，X 里 NaN 保留，由训练侧 impute。"""
    X = np.vstack([extract_one(r["audio_path"], r.get("transcript"), sr=sr,
                               vad_mode=vad_mode, delta_db=delta_db)
                   for r in records])
    if verbose:
        n_bad = int(np.isnan(X).all(axis=1).sum())
        print(f"  [temporal] {X.shape[0]} 条 × {X.shape[1]} 维"
              f"{f'，{n_bad} 条全空' if n_bad else ''}")
    return X


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--text", default=None)
    a = ap.parse_args()
    v = extract_one(a.wav, a.text)
    for n, x in zip(FEATURE_NAMES, v):
        print(f"{n:22s} {x:.4f}" if np.isfinite(x) else f"{n:22s} nan")
