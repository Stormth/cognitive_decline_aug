"""回译增广（back-translation）：Hlédiková 2022 报告里最强的文本算子。

做法：英 → L → 英 两跳，返回英文。L 取 de / ru（论文里俄语最好、德语次之）。

**为什么默认用 NLLB 而不是通用 LLM**：
论文用的是专门的 MT 系统；LLM 会把"翻译"顺手改成润色，改写幅度与错误分布都偏大，
复现出来就不是同一个算子了。NLLB-600M 只有 2.5GB，既接近原设置，
也不会跟别人抢卡（实测 27B LLM 在共享节点上连续两次 CUDA OOM）。
需要时可以用 `--backend llm` 走本地 Qwen，仅作对照。

用法：
    python scripts/backtranslate.py --dataset adress --langs de ru \
        --out-dir outputs/exp1/bt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.io import write_jsonl
from src.common.splits import resolve_official
from src.data.dataset import load_records

LANG_CODE = {"ru": "rus_Cyrl", "de": "deu_Latn", "zh": "zho_Hans", "fr": "fra_Latn"}
LANG_NAME = {"ru": "Russian", "de": "German", "zh": "Chinese", "fr": "French"}


def nllb_translate(model_dir, texts, src, tgt, batch_size=8, max_new_tokens=256):
    """NLLB 单跳翻译。src/tgt 是 NLLB 语言码（eng_Latn / deu_Latn / rus_Cyrl）。"""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, src_lang=src)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    bos = tok.convert_tokens_to_ids(tgt)

    outs = []
    for i in range(0, len(texts), batch_size):
        part = texts[i:i + batch_size]
        enc = tok(part, return_tensors="pt", padding=True, truncation=True,
                  max_length=512).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, forced_bos_token_id=bos,
                                 max_new_tokens=max_new_tokens, num_beams=1)
        outs.extend(tok.batch_decode(gen, skip_special_tokens=True))
        print(f"  {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    return outs


def llm_translate(model_dir, texts, lang, batch_size=6, max_new_tokens=220):
    """对照实现：让通用 LLM 做翻译（改写幅度更大，仅作 sanity check）。"""
    from src.exp1_text_aug.generate import LocalGenerator
    gen = LocalGenerator(model_dir, max_new_tokens=max_new_tokens, temperature=0.3,
                         top_p=0.9, batch_size=batch_size, thinking=False)
    if lang == "en":
        prompts = [f"Translate the following text back into English. "
                   f"Keep disfluencies. Output only the translation.\n\n{t}" for t in texts]
    else:
        name = LANG_NAME.get(lang, lang)
        prompts = [f"Translate the following spoken transcript into {name}. Keep "
                   f"disfluencies (uh, um, false starts). Output only the translation.\n\n{t}"
                   for t in texts]
    return [x.strip() for x in gen.generate(prompts)]


def main(args):
    recs = [r for r in load_records(args.dataset) if (r.get("transcript") or "").strip()]
    off = resolve_official({"split": {}}, "auto", recs, dataset=args.dataset)
    if off and args.train_only:
        tr, _, name = off
        recs = [recs[i] for i in tr]
        print(f"[split] 只用官方 train {len(recs)} 条（{name} 不参与生成）")
    if args.limit:
        recs = recs[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    srcs = [r["transcript"] for r in recs]

    for lang in args.langs:
        code = LANG_CODE[lang]
        print(f"[{lang}] en -> {lang} ...", flush=True)
        if args.backend == "nllb":
            mid = nllb_translate(args.model, srcs, "eng_Latn", code,
                                 batch_size=args.batch_size)
            print(f"[{lang}] {lang} -> en ...", flush=True)
            back = nllb_translate(args.model, mid, code, "eng_Latn",
                                  batch_size=args.batch_size)
        else:
            mid = llm_translate(args.model, srcs, lang, batch_size=args.batch_size)
            back = llm_translate(args.model, mid, "en", batch_size=args.batch_size)

        rows = []
        for r, tgt, fin in zip(recs, mid, back):
            fin = " ".join((fin or "").split())
            if len(fin) < 20:
                continue
            rows.append({**r,
                         "sample_id": f'{r["sample_id"]}__bt{lang}',
                         "source_id": r["sample_id"],
                         "transcript": fin,
                         "aug_kind": f"bt_{lang}",
                         "bt_mid": (tgt or "")[:400]})
        path = out_dir / f"bt_{lang}.jsonl"
        write_jsonl(rows, path)
        print(f"[out] {lang}: {len(rows)}/{len(recs)} -> {path}")
        if rows:
            print("  原文:", recs[0]["transcript"][:110])
            print("  中间:", rows[0]["bt_mid"][:110])
            print("  回译:", rows[0]["transcript"][:110])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adress")
    ap.add_argument("--langs", nargs="+", default=["de", "ru"])
    ap.add_argument("--out-dir", default="outputs/exp1/bt")
    ap.add_argument("--backend", default="nllb", choices=["nllb", "llm"])
    ap.add_argument("--model", default="/work/shared/plms/models/nllb-200-600M")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--train-only", action="store_true", default=True)
    ap.add_argument("--all", dest="train_only", action="store_false")
    main(ap.parse_args())
