"""闭环验证：声学变换是否"只动了目标特征"。

这是 H1（双轴解耦）唯一可证伪的形式：如果拉伸语速会连带改变停顿结构，
那"声学轴"就不是一根轴，而是混在一起的一团。所以每个变换都要过这张表：
- 目标特征：配对检验显著、效应量大（|d| 优先）
- 非目标特征：不显著（或 |d| < 0.3）

运行：
    python scripts/verify_transforms.py --dataset adress --n 16
    python scripts/verify_transforms.py --dataset tjuad_2_1 --n 12 --transform stretch
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.acoustic_features import FEATURE_NAMES, extract_one
from src.data.dataset import load_records
from src.exp2_speech_aug.transforms import (PARAM_GRID, TARGET_FEATURES,
                                            apply_transform)


def feats_of(y, sr):
    """写临时 wav 再抽特征，保证与训练时走同一条代码路径。"""
    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, y, sr)
        path = f.name
    try:
        return np.array(extract_one(path))
    finally:
        Path(path).unlink(missing_ok=True)


def main(args):
    recs = [r for r in load_records(args.dataset) if r.get("audio_path")]
    recs = recs[: args.n]
    if not recs:
        print("没有可用音频（检查 audio_path）")
        return
    import librosa
    print(f"[data] {args.dataset} 用 {len(recs)} 条音频做闭环验证")

    kinds = [args.transform] if args.transform else list(PARAM_GRID)
    for kind in kinds:
        for param in PARAM_GRID[kind]:
            base, after = [], []
            for r in recs:
                y, sr = librosa.load(r["audio_path"], sr=16000, mono=True)
                f0 = feats_of(y, sr)
                y2 = apply_transform(y, sr, kind, param)
                f2 = feats_of(y2, sr)
                base.append(f0)
                after.append(f2)
            base = np.array(base)
            after = np.array(after)

            from scipy.stats import wilcoxon
            rows = []
            for j, name in enumerate(FEATURE_NAMES):
                a, b = base[:, j], after[:, j]
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() < 5 or np.nanstd(a[ok]) < 1e-9:
                    continue
                d = (b[ok] - a[ok]) / np.nanstd(a[ok])       # 以 SD 为单位的变化
                try:
                    p = float(wilcoxon(b[ok] - a[ok]).pvalue)
                except ValueError:
                    p = 1.0
                rows.append((name, float(np.nanmean(d)), p))

            rows.sort(key=lambda x: -abs(x[1]))
            targets = set(TARGET_FEATURES[kind])
            hit = [r for r in rows if r[0] in targets]
            print(f"\n=== {kind}({param})  n={len(recs)} ===")
            print(f"  目标特征："
                  + "  ".join(f"{n} {d:+.2f}sd p={p:.1e}" for n, d, p in hit[:6])
                  if hit else "  目标特征：无")
            off = [r for r in rows if r[0] not in targets and r[2] < 0.05 and abs(r[1]) > 0.3]
            print(f"  非目标但被动了（|d|>0.3 且 p<.05，共 {len(off)} 项）："
                  + (", ".join(f"{n}({d:+.2f})" for n, d, _ in off[:8]) if off else "无 ✅"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adress")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--transform", default=None,
                    choices=["stretch", "pause_extend", "pause_trim", "pitch"])
    main(ap.parse_args())
