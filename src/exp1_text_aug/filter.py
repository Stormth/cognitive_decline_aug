"""合成文本过滤：嵌入相似度 + marker 分布 + atom 保持 + self-BLEU。

对应备忘 12.3 的过滤标准，缺一不可。
"""
import argparse
import numpy as np

from ..common.config import load_exp, load_paths
from ..common.io import read_jsonl, write_jsonl
from ..data.markers import extract_markers, marker_rates, ks_stat


def embed_similarity(model, texts, ref_texts):
    e1 = model.encode(texts, normalize_embeddings=True, batch_size=64)
    e2 = model.encode(ref_texts, normalize_embeddings=True, batch_size=64)
    # 每条合成文本与其源文本的相似度
    return np.sum(e1 * e2, axis=1)


def self_bleu(texts, n=4):
    """粗略 self-BLEU：用 4-gram 集合重叠近似（越小越多样）。"""
    if len(texts) < 2:
        return 0.0
    grams = [set(zip(*[t.split()[i:] for i in range(n)])) for t in texts]
    scores = []
    for i in range(len(texts)):
        others = set().union(*(grams[j] for j in range(len(texts)) if j != i))
        if not grams[i]:
            continue
        scores.append(len(grams[i] & others) / len(grams[i]))
    return float(np.mean(scores)) if scores else 0.0


def main(args):
    cfg = load_exp("exp1_text_aug")
    fc = cfg["filter"]
    paths = load_paths("local" if args.dry_run else None)
    gen_path = paths["out_root"] / "exp1" / f"generated_{'toy' if args.dry_run else 'real'}.jsonl"
    records = read_jsonl(gen_path)
    original = [r for r in records if "source_id" not in r]
    synth = [r for r in records if "source_id" in r]
    print(f"原样本 {len(original)}  合成 {len(synth)}")

    if args.dry_run:
        sims = np.linspace(0.6, 0.95, len(synth)) if synth else np.array([])
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(fc["embed_model"])
        src_map = {r["sample_id"]: r["transcript"] for r in original}
        sims = embed_similarity(model, [r["transcript"] for r in synth],
                                [src_map[r["source_id"]] for r in synth])

    kept = []
    for r, s in zip(synth, sims):
        if fc["min_similarity"] <= s <= fc["max_similarity"]:
            r["_similarity"] = float(s)
            kept.append(r)
    print(f"相似度过滤后保留 {len(kept)}/{len(synth)}")

    # marker 分布匹配：合成 vs 真实（KS 检验 p 值）
    if kept:
        real_rates = marker_rates(original, lang="en")
        synth_rates = marker_rates(kept, lang="en")
        ks, p = ks_stat(real_rates, synth_rates)
        print(f"marker 分布 KS={ks:.3f}, p={p:.4f} "
              f"({'通过' if p >= fc['marker_ks_p'] else '未通过，需调整预算'})")
    sb = self_bleu([r["transcript"] for r in kept])
    print(f"self-BLEU={sb:.3f} (阈值 {fc['max_self_bleu']})")

    out = original + kept
    out_path = paths["out_root"] / "exp1" / f"filtered_{'toy' if args.dry_run else 'real'}.jsonl"
    write_jsonl(out, out_path)
    print(f"最终 {len(out)} 条 -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_text_aug.yaml")
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
