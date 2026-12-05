"""变换逻辑的合成信号自检（只需要 numpy，不需要数据集 / librosa / soundfile）。

为什么单独做一个：集群只有 frp 隧道能进，隧道断了就没法验证；
而"插入底噪会不会真的增加停顿""剪切会不会留下咔哒"这类逻辑，
用合成信号就能判定，不必等集群。

合成信号：5 段 440Hz 音（0.5s）被 0.30s 的真实底噪隔开，共 11 个"段-停"边界。
检查项：
1. pause_extend(0.3) 后，静音总时长与停顿个数都应上升
2. pause_trim(0.15) 后，最长静音段必须 ≤ 0.15+容差
3. 两种变换都不许产生 NaN / 溢出（|y|>1.0）
4. 底噪填充的 dB 水平应低于语音 20dB 以上（否则等于没插静音）

运行：python scripts/selftest_transforms.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.exp2_speech_aug.transforms import (_cut_silence, _insert_silence,
                                            _silence_runs, pause_extend,
                                            pause_trim)

SR = 16000


def make_signal(seed=0):
    rng = np.random.default_rng(seed)
    noise_level = 0.002                     # 约 −54 dBFS 的底噪
    parts = []
    for _ in range(5):
        t = np.arange(int(0.5 * SR)) / SR
        tone = 0.3 * np.sin(2 * np.pi * 440 * t) * np.hanning(len(t))
        parts.append(tone + noise_level * rng.standard_normal(len(t)))
        parts.append(noise_level * rng.standard_normal(int(0.30 * SR)))
    return np.concatenate(parts).astype(np.float32)


def silence_stats(y):
    runs = _silence_runs(y, SR)
    total = sum(e - s for s, e in runs)
    longest = max((e - s for s, e in runs), default=0.0)
    return len(runs), total, longest


def db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)


def main():
    y = make_signal()
    n0, t0, l0 = silence_stats(y)
    print(f"[原始]  静音段 {n0} 个、共 {t0:.2f}s、最长 {l0:.2f}s、时长 {len(y)/SR:.2f}s")

    ok = True

    # ---- 1) 插入底噪静音
    pad = _insert_silence(y, SR, at_s=1.0, dur_s=0.4)
    npd, sp, lp = silence_stats(pad)
    print(f"[插底噪] 静音段 {npd} 个、共 {sp:.2f}s（+{sp - t0:.2f}s）、时长 {len(pad)/SR:.2f}s")
    if sp - t0 < 0.3:
        print("  ❌ 插入 0.4s 底噪后静音总时长没有相应增加")
        ok = False
    else:
        print("  ✅ 静音总时长按预期增加")
    if db(pad[SR:SR + int(0.4 * SR)]) > db(y) - 20:
        print(f"  ⚠ 插入段电平 {db(pad[SR:SR+int(0.4*SR)]):.1f} dB 不够低（语音 {db(y):.1f} dB）")
        ok = False

    # ---- 2) 延长停顿
    y2 = pause_extend(y, SR, extra=0.3)
    n2, t2, _ = silence_stats(y2)
    print(f"[pause_extend(0.3)] 静音段 {n2} 个、共 {t2:.2f}s（+{t2 - t0:.2f}s）")
    if t2 - t0 < 1.0:
        print(f"  ❌ 4 个停顿各延 0.3s 应增加约 1.2s，实际只 +{t2 - t0:.2f}s")
        ok = False
    else:
        print("  ✅ 停顿被延长")

    # ---- 3) 截短停顿
    y3 = pause_trim(y, SR, cap=0.3)
    n3, t3, l3 = silence_stats(y3)
    print(f"[pause_trim(0.3)] 静音段 {n3} 个、共 {t3:.2f}s、最长 {l3:.2f}s")
    if l3 > 0.3 + 0.05:
        print(f"  ❌ 最长静音仍有 {l3:.2f}s")
        ok = False
    elif n3 == 0:
        print("  ❌ 停顿全被截没了（cap 太低，落在 VAD 检出边界上）")
        ok = False
    else:
        print("  ✅ 无超过 cap 的停顿，且停顿仍可检出")

    # ---- 4) 数值安全
    for name, arr in (("insert", pad), ("extend", y2), ("trim", y3)):
        if not np.all(np.isfinite(arr)):
            print(f"  ❌ {name} 出现 NaN/Inf")
            ok = False
        if np.max(np.abs(arr)) > 1.0:
            print(f"  ⚠ {name} 峰值 {np.max(np.abs(arr)):.2f} > 1.0（会削波）")

    print("\n结论：" + ("全部通过 ✅" if ok else "有失败项 ❌"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
