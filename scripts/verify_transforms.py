"""闭环验证：声学变换是否"只动了目标轴"。

这是 H1（双轴解耦）唯一可证伪的形式：如果拉伸语速会连带改变停顿结构，
那"声学轴"就不是一根轴，而是混在一起的一团。所以每个变换都要过这张表。

两个统计口径的坑（本轮踩过，别重复）：
1. **分母要用配对差的标准差（Cohen's dz），不是跨文件 SD。**
   变换是逐文件施加的，跨文件方差（录音长度差 3–5 倍）会把效应量压掉一个量级，
   得出"伪影比效应还大"的假结论。
2. **判据要按"轴"而不是按"单个特征"。**
   停顿变短必然连带 pause_rate / seg_rate 变化——它们属于同一条节奏轴，不算越界。
   `AXES` 定义了三条轴：节奏（时长/停顿/发声段/语速）、基频、频谱。

运行：
    python scripts/verify_transforms.py --dataset adress --n 12
    python scripts/verify_transforms.py --dataset adress --n 12 --only stretch:1.11 pitch:1.5
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.acoustic_features import FEATURE_NAMES, extract_one
from src.data.dataset import load_records
from src.exp2_speech_aug.transforms import TARGET_FEATURES, apply_transform

# 三条轴：变换只允许动自己那条
AXES = {
    "rhythm": ["dur_total", "speech_ratio", "pause_ratio", "n_pauses", "pause_rate_per_min",
               "pause_mean", "pause_median", "pause_max", "pause_std", "n_long_pauses",
               "long_pause_ratio", "n_very_long_pauses", "n_segments", "seg_rate_per_min",
               "seg_mean", "seg_std", "seg_max", "onset_latency", "trailing_silence",
               "n_units", "articulation_rate", "overall_rate", "speech_dur"],
    "pitch": ["f0_mean", "f0_std", "f0_range", "f0_iqr", "jitter_local", "f0_slope",
              "shimmer_local"],
    "spectral": [f"mfcc{i}_{s}" for i in range(1, 14) for s in ("mean", "std")]
                + ["centroid_mean", "centroid_std", "zcr_mean", "zcr_std",
                   "rms_mean_db", "rms_std_db"],
}
FEAT_AXIS = {f: ax for ax, fs in AXES.items() for f in fs}

# 变换 -> 允许动的轴
ALLOWED_AXIS = {"null_shift": set(), "add_noise": {"spectral"}, "stretch": {"rhythm"}, "stretch_sox": {"rhythm"},
                "pause_extend": {"rhythm"}, "pause_trim": {"rhythm"},
                "pitch": {"pitch"}}


VAD = "relative"          # 由 --vad 覆盖；改口径后同一变换的"污染"会变，必须一起报


def feats_of(y, sr):
    """写临时 wav 再抽特征，保证与训练时走同一条代码路径。"""
    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, y, sr)
        path = f.name
    try:
        return np.array(extract_one(path, vad_mode=VAD))
    finally:
        Path(path).unlink(missing_ok=True)


def f0_probe(y, sr):
    """在能量最高的 300ms 窗上估 F0（一个稳定元音段，比全文件 pyin 快且更"物理"）。

    用途：区分"音频真的变了"与"只是文件级特征聚合口径变了"。
    如果 stretch 后这一个稳定段的 F0 几乎不变（比值≈1.00），
    那么文件级 f0_std/f0_iqr 的变化就只能来自统计口径，而不是基频被改。
    """
    import librosa
    win = int(0.3 * sr)
    hop = int(0.05 * sr)
    if len(y) < win:
        return float("nan")
    rms = librosa.feature.rms(y=y, frame_length=win, hop_length=hop)[0]
    i = int(np.argmax(rms)) * hop
    seg = y[i:i + win]
    if len(seg) < win // 2:
        return float("nan")
    try:
        f0 = librosa.yin(seg, fmin=60, fmax=400, sr=sr)
    except Exception:
        return float("nan")
    return float(np.nanmedian(f0))


def paired_stats(a, b):
    """返回 (mean_rel, dz, p)。b 是变换后。"""
    from scipy.stats import wilcoxon
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return None
    d = b[ok] - a[ok]
    sd = np.std(d, ddof=1)
    dz = float(np.mean(d) / sd) if sd > 1e-12 else 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = float(np.nanmedian(np.where(np.abs(a[ok]) > 1e-9, d / np.abs(a[ok]), np.nan)))
    try:
        p = float(wilcoxon(d).pvalue)
    except ValueError:
        p = 1.0
    return rel, dz, p


def main(args):
    global VAD
    VAD = args.vad
    recs = [r for r in load_records(args.dataset) if r.get("audio_path")][: args.n]
    if not recs:
        print("没有可用音频（检查 audio_path）")
        return
    import librosa
    print(f"[data] {args.dataset} 用 {len(recs)} 条音频；VAD={VAD}；"
          f"判据：配对 dz>0.5 且 p<.05 视为'动了'")

    todo = []
    if args.only:
        for spec in args.only:
            k, v = spec.split(":")
            todo.append((k, float(v)))
    else:
        todo = [("add_noise", 15.0), ("null_shift", 10.0), ("stretch", 1.11), ("stretch_sox", 1.11), ("stretch_sox", 0.9),
                ("pause_trim", 0.3), ("pause_extend", 0.3),
                ("pitch", 1.5), ("pitch", -1.5)]

    for kind, param in todo:
        base, after, dur_ratio, f0_ratio = [], [], [], []
        for r in recs:
            y, sr = librosa.load(r["audio_path"], sr=16000, mono=True)
            y2 = apply_transform(y, sr, kind, param)
            base.append(feats_of(y, sr))
            after.append(feats_of(y2, sr))
            dur_ratio.append(len(y2) / max(len(y), 1))
            f1, f2 = f0_probe(y, sr), f0_probe(y2, sr)
            if np.isfinite(f1) and np.isfinite(f2) and f1 > 0:
                f0_ratio.append(f2 / f1)
        base, after = np.array(base), np.array(after)

        allowed = ALLOWED_AXIS[kind]
        inside, outside, targets = [], [], []
        for j, name in enumerate(FEATURE_NAMES):
            st = paired_stats(base[:, j], after[:, j])
            if st is None:
                continue
            rel, dz, p = st
            moved = abs(dz) > 0.5 and p < 0.05
            if not moved:
                continue
            ax = FEAT_AXIS.get(name, "?")
            (inside if ax in allowed else outside).append((name, rel, dz, p, ax))
            if name in TARGET_FEATURES.get(kind, []):
                targets.append((name, rel, dz, p))

        print(f"\n=== {kind}({param})  允许动的轴={sorted(allowed)} ===")
        if dur_ratio:
            print(f"  物理检查：时长×{np.median(dur_ratio):.3f}"
                  + (f"，稳定段 F0×{np.median(f0_ratio):.3f}" if f0_ratio else ""))
        ok = [t for t in targets if abs(t[2]) > 0.5]
        print(f"  目标特征：" + ("  ".join(f"{n} dz={dz:+.2f}(p={p:.0e})" for n, rel, dz, p in ok)
                                or "❌ 没动"))
        print(f"  同轴其它项（正常，共 {len(inside)}）："
              + (", ".join(f"{n}{dz:+.1f}" for n, _, dz, _, _ in inside[:6]) or "无"))
        print(f"  ⚠ 跨轴污染（共 {len(outside)}）："
              + (", ".join(f"{n}[{ax}]{dz:+.1f}" for n, _, dz, _, ax in outside[:8]) or "无 ✅"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adress")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--only", nargs="*", default=None, help="如 stretch:1.11 pitch:1.5")
    ap.add_argument("--vad", default="relative", choices=["relative", "floor", "absolute"])
    main(ap.parse_args())
