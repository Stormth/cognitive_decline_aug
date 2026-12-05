"""声学轴增广：对真实录音施加"只动声学轴"的变换，生成配对副本。

**这个实验在检验什么（很重要，别读错）**
变换不改认知状态，所以副本的 label/MoCA 与原文件一致。这不等于"没有用"：
停顿结构同时承载两样东西——
  (a) 认知性的说话迟缓（真信号）
  (b) 录音/说话风格等干扰（nuisance）
如果模型只靠 (a)，增广应当中性或有益（它扩展了同一认知状态下的声学变化范围）；
如果模型其实抓的是 (b) 的捷径，增广就会掉点。**两种结果都可解释，都必须报。**

**为什么副本要标 `aug_of`**
下游按 speaker 分组做 CV 时，只能让副本进入其母本说话人所在的训练折；
跨折泄漏会让结论虚高（文本轨已经踩过一次）。

用法：
    python -m src.exp2_speech_aug.augment --dataset adress \
        --transform pause_trim:0.3 --out-dir outputs/exp2/aug_trim
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ..common.io import write_jsonl
from ..data.dataset import load_records
from ..common.splits import resolve_official
from .transforms import apply_transform


def parse_spec(spec):
    kind, _, param = spec.partition(":")
    return kind, float(param) if param else None


def main(args):
    import librosa
    import soundfile as sf

    recs = [r for r in load_records(args.dataset) if r.get("audio_path")]
    if args.train_only:
        off = resolve_official({"split": {}}, "auto", recs, dataset=args.dataset)
        if off:
            tr_idx, _, name = off
            recs = [recs[i] for i in tr_idx]
            print(f"[split] 只用官方 train {len(recs)} 条（避免把测试集变体带进训练）")
    recs = recs[: args.limit] if args.limit else recs

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [parse_spec(s) for s in args.transform]
    rows, skipped = [], 0
    for i, r in enumerate(recs):
        try:
            y, sr = librosa.load(r["audio_path"], sr=16000, mono=True)
        except Exception as e:
            skipped += 1
            print(f"  [skip] {r['sample_id']}: {e}")
            continue
        for kind, param in specs:
            y2 = apply_transform(y, sr, kind, param)
            peak = float(np.max(np.abs(y2))) if len(y2) else 0.0
            if peak > 0.99:                      # 防止写盘削波
                y2 = y2 * (0.99 / peak)
            tag = f"{kind}{param:g}"
            name = f"{r['sample_id']}__{tag}.wav"
            sf.write(out_dir / name, y2, sr)
            rows.append({**r,
                         "sample_id": f"{r['sample_id']}__{tag}",
                         "audio_path": str(out_dir / name),
                         "aug_of": r["sample_id"],
                         "aug_kind": kind, "aug_param": param,
                         "dur_aug": round(len(y2) / sr, 3)})
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(recs)} ...", flush=True)

    out_jsonl = out_dir / "augmented.jsonl"
    write_jsonl(rows, out_jsonl)
    meta = {"dataset": args.dataset, "transform": args.transform,
            "n_real": len(recs), "n_aug": len(rows), "skipped": skipped,
            "out_dir": str(out_dir)}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"[out] {len(rows)} 条增广 -> {out_jsonl}（跳过 {skipped}）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adress")
    ap.add_argument("--transform", nargs="+", required=True, help="如 pause_trim:0.3")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--train-only", action="store_true", default=True)
    ap.add_argument("--all", dest="train_only", action="store_false")
    main(ap.parse_args())
