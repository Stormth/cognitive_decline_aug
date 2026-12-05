"""回译增广（back-translation）：Hlédiková 2022 报告里最强的文本算子。

做法：英 → L → 英 两跳，用本地 LLM 当翻译器。L 取 ru / de（论文里俄语最好、德语次之）。

**为什么要注明"近似"**：论文用的是专门的 MT 系统，我们用的是通用 LLM，
回译的改写幅度与错误分布不同。所以这条结果只能表述为
"Hlédiková 式回译（LLM 近似实现）"，不能声称与原文逐字一致。

用法：
    python scripts/backtranslate.py --dataset adress --langs ru de \
        --out-dir outputs/exp1/bt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.io import write_jsonl
from src.data.dataset import load_records
from src.common.splits import resolve_official

LANG_NAME = {"ru": "Russian", "de": "German", "zh": "Chinese", "fr": "French"}

TO_L = ("Translate the following spoken transcript into {name}. "
        "Keep the disfluencies (uh, um, false starts) as they are. "
        "Output only the translation, no explanation.\n\n{text}")

TO_EN = ("Translate the following {name} text back into English, keeping it spoken and "
         "verbatim (keep uh/um if present). Output only the English text.\n\n{text}")


def main(args):
    from src.exp1_text_aug.generate import LocalGenerator

    recs = [r for r in load_records(args.dataset) if (r.get("transcript") or "").strip()]
    off = resolve_official({"split": {}}, "auto", recs, dataset=args.dataset)
    if off and args.train_only:
        tr, _, name = off
        recs = [recs[i] for i in tr]
        print(f"[split] 只用官方 train {len(recs)} 条（EVAL={name} 不参与生成）")
    if args.limit:
        recs = recs[: args.limit]

    gen = LocalGenerator("/work/shared/plms/Qwen3.6", max_new_tokens=args.max_new_tokens,
                         temperature=0.3, top_p=0.9, batch_size=args.batch_size,
                         thinking=False)
    print("[model] Qwen3.6 已加载")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for lang in args.langs:
        name = LANG_NAME.get(lang, lang)
        fwd = [TO_L.format(name=name, text=r["transcript"]) for r in recs]
        mid = gen.generate(fwd)
        mid = [m.strip() for m in mid]
        bwd = [TO_EN.format(name=name, text=m) for m in mid]
        back = gen.generate(bwd)
        back = [b.strip() for b in back]

        rows, kept = [], 0
        for r, src_en, tgt, fin in zip(recs, fwd, mid, back):
            fin = " ".join(fin.split())
            if len(fin) < 20 or not fin.strip():
                continue
            kept += 1
            rows.append({**r,
                         "sample_id": f'{r["sample_id"]}__bt{lang}',
                         "source_id": r["sample_id"],
                         "transcript": fin,
                         "aug_kind": f"bt_{lang}",
                         "bt_mid": tgt[:400]})
        path = out_dir / f"bt_{lang}.jsonl"
        write_jsonl(rows, path)
        print(f"[out] {lang}: {kept}/{len(recs)} 条 -> {path}")
        if rows:
            print("  原文:", recs[0]["transcript"][:110])
            print("  回译:", rows[0]["transcript"][:110])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adress")
    ap.add_argument("--langs", nargs="+", default=["ru", "de"])
    ap.add_argument("--out-dir", default="outputs/exp1/bt")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--train-only", action="store_true", default=True)
    ap.add_argument("--all", dest="train_only", action="store_false")
    main(ap.parse_args())
