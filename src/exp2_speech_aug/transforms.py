"""声学轴的可控变换：把 H1 的"老年声学轴"做成可直接测量、可证伪的操作。

为什么不用 TTS（README P2）：共享盘只有 ASR / 声学编码器（whisper、wavlm、qwen2-audio、
Qwen2.5-Omni），没有 CosyVoice / VITS / XTTS。而 `librosa + sox + ffmpeg` 都在。
所以声学轴改成**信号级变换**，好处是每个变换都能用 61 维特征闭环验证：
"目标特征动了、非目标特征没动"，这是 TTS 给不了的确定性。

三个变换（每个都有明确的目标特征）：
- `stretch`      : 语速缩放 r，目标 articulation_rate / dur_total
- `pause_extend` : 把已有停顿延长 x 秒，目标 pause_ratio / n_long_pauses
- `pause_trim`   : 把停顿截到 ≤ cap 秒，目标反向（pause_ratio 降）
- `pitch`        : 移调 n 半音，目标 f0_mean（应只动基频，不动时长与停顿）

使用：
    from src.exp2_speech_aug.transforms import TRANSFORMS, apply_transform
    y2 = apply_transform(y, sr, "stretch", 1.15)
"""
import numpy as np

SR_DEFAULT = 16000

# 每个变换的"目标特征"（用于闭环验证：这些必须动，其余不应动）
TARGET_FEATURES = {
    "stretch": ["dur_total", "articulation_rate", "overall_rate", "speech_ratio"],
    "stretch_sox": ["dur_total", "articulation_rate", "overall_rate", "speech_ratio"],
    "add_noise": [],            # 无目标轴：它动的是干扰，不是信号
    "pause_extend": ["pause_ratio", "pause_mean", "n_long_pauses", "long_pause_ratio"],
    "pause_trim": ["pause_ratio", "pause_mean", "n_long_pauses"],
    "pitch": ["f0_mean", "f0_std"],
}

# 每个变换的默认参数网格（后续扫倍数用）
PARAM_GRID = {
    "stretch": [0.9, 0.94, 1.06, 1.11],
    "stretch_sox": [0.9, 1.11],
    "add_noise": [20.0, 12.0],
    "pause_extend": [0.15, 0.30],
    "pause_trim": [0.3, 0.4],
    "pitch": [-1.5, 1.5],
}


# ------------------------------------------------------------------ 工具
def _silence_runs(y, sr, frame_ms=25, hop_ms=10, rel_db=28, min_pause=0.15):
    """能量法找静音段，返回 [(start_s, end_s), ...]。

    与 `acoustic_features._vad` 保持同一口径（相对自适应阈值 + 最短停顿 150ms），
    否则"变换前后的停顿定义"不一致，闭环验证就失去意义。
    """
    win = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    if len(y) < win:
        return []
    n = 1 + (len(y) - win) // hop
    rms = np.array([np.sqrt(np.mean(y[i * hop:i * hop + win] ** 2) + 1e-12) for i in range(n)])
    db = 20 * np.log10(rms + 1e-12)
    floor, peak = np.percentile(db, 10), np.percentile(db, 95)
    thr = floor + np.clip(0.35 * (peak - floor), 5, 12)
    silent = db < thr
    runs, start = [], None
    for i, s in enumerate(silent):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if (i - start) * hop / sr >= min_pause:
                runs.append((start * hop / sr, i * hop / sr))
            start = None
    if start is not None and (n - start) * hop / sr >= min_pause:
        runs.append((start * hop / sr, n * hop / sr))
    return runs


def _floor_pad(y, sr, n_samples):
    """用文件自身最安静的片段拼出底噪，代替数字静音（np.zeros）。

    为什么不能用 zeros（C26 的成因）：VAD 阈值取自身 p10/p95 百分位，
    插入 −120 dB 的零会把 p10 拉到 −120 dB，阈值随之下移，
    真实停顿（约 −50 dB）反而被判成语音，于是"加了静音，pause_ratio 反降"。
    用真实底噪填充，dB 分布形状不变，阈值也就稳定。
    """
    win = max(int(0.05 * sr), 1)
    n = len(y) // win
    if n < 2:
        return np.zeros(n_samples, dtype=y.dtype)
    rms = np.sqrt(np.mean(y[:n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    # 取 p10 分位的窗口，且增益 1.0：必须与文件自身的静音电平一致。
    # 若再压 6dB（曾这么做过），p10 会被拉低 → 阈值随之下移 → 停顿又检不出来。
    order = np.argsort(rms)
    i = int(order[max(int(0.1 * n), 0)])
    seg = y[i * win:(i + 1) * win]
    reps = int(np.ceil(n_samples / max(len(seg), 1)))
    return np.tile(seg, reps)[:n_samples].astype(y.dtype)


def _fade_concat(a, b, fade):
    """交叉淡化拼接，避免剪切点产生咔哒（C29 的成因）。"""
    if fade <= 1 or len(a) < fade or len(b) < fade:
        return np.concatenate([a, b])
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    return np.concatenate([a[:-fade],
                           a[-fade:] * (1 - ramp) + b[:fade] * ramp,
                           b[fade:]])


def _insert_silence(y, sr, at_s, dur_s):
    """在 at_s 秒处插入 dur_s 秒"底噪静音"（不改采样率）。"""
    i = int(at_s * sr)
    pad = _floor_pad(y, sr, int(dur_s * sr))
    return np.concatenate([y[:i], pad, y[i:]])


def _cut_silence(y, sr, start_s, end_s, keep_s, fade_ms=10.0):
    """把 [start_s, end_s) 的静音截到 keep_s 秒，并在接缝处交叉淡化。"""
    s, e = int(start_s * sr), int(end_s * sr)
    keep = int(keep_s * sr)
    fade = int(sr * fade_ms / 1000)
    return _fade_concat(y[:s + keep], y[e:], fade)


# ------------------------------------------------------------------ 变换
def stretch(y, sr, rate=1.1):
    """语速缩放（librosa 相位声码器）：rate>1 变快。

    ⚠ 实测（`verify_transforms.py`）会污染基频轴：f0_std / jitter_local / f0_slope
    各动约 1 个标准差。优先用 `stretch_sox`（WSOLA，保基频更好）。
    """
    import librosa
    return librosa.effects.time_stretch(y.astype(np.float32), rate=float(rate))


def stretch_sox(y, sr, rate=1.1):
    """语速缩放（sox WSOLA `tempo` 滤镜）：对基频微结构比相位声码器友好。

    WSOLA 只做时间轴重排，不改采样点，理论上不产生 jitter 伪影；
    实测差异见 README C27。
    """
    import shutil
    import subprocess
    import tempfile
    import soundfile as sf
    if shutil.which("sox") is None:      # 本地 Windows 没装 sox，退回 librosa
        return stretch(y, sr, rate)
    with tempfile.TemporaryDirectory() as d:
        src, dst = f"{d}/in.wav", f"{d}/out.wav"
        sf.write(src, y, sr)
        subprocess.run(["sox", src, dst, "tempo", f"{float(rate):.3f}"],
                       check=True, capture_output=True)
        out, _ = sf.read(dst, dtype="float32")
    return out


def pause_extend(y, sr, extra=0.3, max_pauses=12):
    """把已有停顿各延长 extra 秒（在停顿中点插入静音，避免切断音节）。"""
    runs = _silence_runs(y, sr)[:max_pauses]
    for s, e in sorted(runs, key=lambda r: r[0], reverse=True):
        y = _insert_silence(y, sr, (s + e) / 2, extra)
    return y


# VAD 的最短停顿是 150ms；cap 若取到 0.15，截完的停顿正好落在检出边界上，
# 会被当成"没有停顿"（实测静音段个数直接归零）。所以下限设成 1.7 倍。
MIN_CAP = 0.25


def pause_trim(y, sr, cap=0.3):
    """把超过 cap 秒的停顿截到 cap 秒（从后往前处理，避免索引错位）。

    cap 不得低于 MIN_CAP，否则"截短"会变成"删掉"。
    """
    cap = max(float(cap), MIN_CAP)
    runs = [r for r in _silence_runs(y, sr) if r[1] - r[0] > cap]
    for s, e in sorted(runs, key=lambda r: r[0], reverse=True):
        y = _cut_silence(y, sr, s, e, cap)
    return y


def pitch(y, sr, n_steps=1.5):
    """移调（保时长）：n_steps 半音。"""
    import librosa
    return librosa.effects.pitch_shift(y.astype(np.float32), sr=sr, n_steps=float(n_steps))


def add_noise(y, sr, snr_db=15.0, seed=0):
    """加白噪声到指定 SNR（默认 15dB）。

    这是**只动干扰、不动信号**的对照：噪声落在频谱/信道一侧，
    不应改变停顿结构与基频。若"噪声增广"中性或有益、而"停顿增广"有害，
    就说明该增广的是 nuisance，不是承载认知信号的那条轴。
    """
    rng = np.random.default_rng(int(seed))
    power = float(np.mean(np.asarray(y, dtype=np.float64) ** 2)) + 1e-12
    noise = rng.standard_normal(len(y)).astype(np.float32)
    noise *= np.sqrt(power / (10 ** (snr_db / 10)))
    out = y + noise
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    return out * (0.99 / peak) if peak > 0.99 else out


def null_shift(y, sr, ms=10.0):
    """空对照：整段波形平移 ms 毫秒（物理内容不变，只改帧对齐）。

    用来测"特征估计器的噪声地板"：如果平移 10ms 就让 jitter/f0 动 1 个 SD，
    那前面测到的"跨轴污染"大部分是对齐噪声，不是变换本身引入的。
    """
    pad = int(sr * ms / 1000)
    if pad <= 0 or pad >= len(y):
        return y.copy()
    return np.concatenate([y[pad:], np.zeros(pad, dtype=y.dtype)])


TRANSFORMS = {
    "null_shift": null_shift,
    "add_noise": add_noise,
    "stretch": stretch,
    "stretch_sox": stretch_sox,
    "pause_extend": pause_extend,
    "pause_trim": pause_trim,
    "pitch": pitch,
}


def apply_transform(y, sr, kind, param):
    if kind not in TRANSFORMS:
        raise ValueError(f"未知变换 {kind}，可选 {list(TRANSFORMS)}")
    return TRANSFORMS[kind](y, sr, param)
