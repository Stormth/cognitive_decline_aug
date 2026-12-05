"""CoSTA 式 TTS 增广：文本 → 语音，用被试**自己的录音**当参考音色。

对应 CoSTA（Interspeech 2026）的 2× self-reference 设置：
同一说话人的转录 → 零样本 TTS（参考音色 = 本人原音频）→ 新的合成音频。
差一处：CoSTA 会给 TTS 加"认知状态"自然语言指令并做微调；这里先做**零样本版**
（不加认知条件），目的是先验证"文本→语音→分类器"这条链在我们的数据上是否通，
而不是直接声称复现了它的增益。

为什么参考音色要用本人：跨说话人合成会把"谁在说"也换掉，
那样增广带来的任何变化都无法归因（H1 的双轴解耦就无从谈起）。

用法：
    python -m src.exp2_speech_aug.tts_augment --dataset adress \
        --out-dir outputs/exp2/tts_selfref --limit 5
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ..common.io import write_jsonl
from ..common.splits import resolve_official
from ..data.dataset import load_records


def _patch_torchaudio_load():
    """让 torchaudio.load 走 soundfile。

    本环境 torch 2.15 的 torchaudio 把 load 转发给 torchcodec（未安装，且装不上匹配版本），
    直接用会抛 "TorchCodec is required"。F5-TTS 内部只用来读参考音频，
    用 soundfile 读成 [1, T] 的 float32 即可，语义一致。
    """
    import soundfile as sf
    import torch
    import torchaudio

    def _load(path, **kw):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.mean(axis=1))
        return wav.unsqueeze(0), sr

    torchaudio.load = _load


def build_f5(ckpt_dir, device="cuda"):
    _patch_torchaudio_load()
    from f5_tts.api import F5TTS
    ckpt = Path(ckpt_dir) / "F5TTS_v1_Base" / "model_1250000.safetensors"
    vocab = Path(ckpt_dir) / "F5TTS_v1_Base" / "vocab.txt"
    if not ckpt.exists():
        raise FileNotFoundError(f"找不到权重 {ckpt}")
    return F5TTS(model="F5TTS_v1_Base", ckpt_file=str(ckpt),
                 vocab_file=str(vocab), device=device)


def main(args):
    import soundfile as sf

    recs = [r for r in load_records(args.dataset)
            if r.get("audio_path") and (r.get("transcript") or "").strip()]
    off = resolve_official({"split": {}}, "auto", recs, dataset=args.dataset)
    if off and args.train_only:
        tr, _, name = off
        recs = [recs[i] for i in tr]
        print(f"[split] 只用官方 train {len(recs)} 条（{name} 不参与生成）")
    if args.limit:
        recs = recs[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f5 = build_f5(args.ckpt_dir, args.device)
    print("[model] F5-TTS 已加载")

    rows, fails = [], 0
    for i, r in enumerate(recs):
        try:
            wav, sr, _ = f5.infer(
                ref_file=r["audio_path"],
                ref_text=r["transcript"],
                gen_text=r.get("gen_text") or r["transcript"],
                speed=args.speed,
                nfe_step=args.nfe,
                remove_silence=args.remove_silence,
                show_info=lambda *a, **k: None,
            )
        except Exception as e:
            fails += 1
            print(f"  [skip] {r['sample_id']}: {type(e).__name__}: {str(e)[:80]}")
            continue
        wav = np.asarray(wav, dtype=np.float32)
        peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
        if peak > 0.99:
            wav = wav * (0.99 / peak)
        name = f"{r['sample_id']}__tts.wav"
        sf.write(out_dir / name, wav, sr)
        rows.append({**r,
                     "sample_id": f"{r['sample_id']}__tts",
                     "source_id": r["sample_id"],
                     "audio_path": str(out_dir / name),
                     "transcript": r.get("gen_text") or r["transcript"],
                     "aug_kind": "tts_selfref",
                     "dur_gen": round(len(wav) / sr, 2)})
        if (i + 1) % 5 == 0:
            print(f"  {i + 1}/{len(recs)}  ok={len(rows)} fail={fails}", flush=True)

    write_jsonl(rows, out_dir / "augmented.jsonl")
    print(f"[out] {len(rows)}/{len(recs)} 条 -> {out_dir/'augmented.jsonl'}（失败 {fails}）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adress")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt-dir", default="/work/shared/plms/models/F5-TTS")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--nfe", type=int, default=32, help="flow matching 步数（默认 32）")
    ap.add_argument("--remove-silence", action="store_true", default=False)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--train-only", action="store_true", default=True)
    ap.add_argument("--all", dest="train_only", action="store_false")
    main(ap.parse_args())
