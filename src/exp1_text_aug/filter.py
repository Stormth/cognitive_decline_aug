"""合成文本过滤：嵌入相似度 + marker 分布 + atom 保持 + self-BLEU。

2026-11-30 修订：
- 合成样本不再和"原样本混在一个文件"里，而是按 source_id 回查数据集原文；
- 相似度支持离线兜底（字符 n-gram Jaccard），集群没网也能跑；
- 语言逐条判断，中文按"每 100 字"算 marker 速率。
"""
import argparse
from pathlib import Path
import numpy as np

from ..common.config import load_exp, load_paths
from ..common.io import read_jsonl, write_jsonl
from ..data.dataset import load_records
from ..data.markers import extract_markers, marker_rates, ks_stat, detect_lang
from ..data.atoms import atom_hits


def embed_similarity(model, texts, ref_texts):
    e1 = model.encode(texts, normalize_embeddings=True, batch_size=64)
    e2 = model.encode(ref_texts, normalize_embeddings=True, batch_size=64)
    return np.sum(e1 * e2, axis=1)


def char_ngram_jaccard(a, b, n=3):
    """离线兜底相似度。中文按字符 3-gram，英文按词 3-gram，值域 [0,1]。"""
    def grams(t):
        t = t.strip()
        if detect_lang(t) == "en":
            w = t.split()
            return {tuple(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))}
        t = "".join(t.split())
        return {t[i:i + n] for i in range(max(len(t) - n + 1, 1))}
    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def self_bleu(texts, n=4):
    """粗略 self-BLEU：用 n-gram 集合重叠近似（越小越多样）。"""
    if len(texts) < 2:
        return 0.0

    def grams(t):
        if detect_lang(t) == "en":
            w = t.split()
            return set(zip(*[w[i:] for i in range(min(n, max(len(w) - 1, 1)))]))
        t = "".join(t.split())
        return {t[i:i + n] for i in range(max(len(t) - n + 1, 1))}

    gs = [grams(t) for t in texts]
    scores = []
    for i in range(len(texts)):
        others = set().union(*(gs[j] for j in range(len(gs)) if j != i))
        if not gs[i]:
            continue
        scores.append(len(gs[i] & others) / len(gs[i]))
    return float(np.mean(scores)) if scores else 0.0


def main(args):
    cfg = load_exp("exp1_text_aug")
    fc = cfg["filter"]
    paths = load_paths("local" if args.dry_run else None)
    ds = args.dataset or cfg["dataset"]
    gen_path = Path(args.gen) if args.gen else (
        paths["out_root"] / "exp1" /
        f"generated_{'toy' if args.dry_run else ds}_{cfg['generation'].get('target_scheme','moca')}.jsonl")
    records = read_jsonl(gen_path)
    synth = [r for r in records if r.get("source_id")]
    print(f"合成样本 {len(synth)}（{gen_path.name}）")

    # 回查原文：只有 train 里的 source 才合法
    src_map = {}
    if not args.dry_run:
        for r in load_records(ds):
            src_map[r["sample_id"]] = r
    else:
        src_map = {r["source_id"]: {"transcript": "嗯这个孩子就是站在那个东西上"} for r in synth}

    missing = [r["sample_id"] for r in synth if r["source_id"] not in src_map]
    if missing:
        print(f"[warn] {len(missing)} 条找不到原文，直接丢弃（示例 {missing[:3]}）")
    synth = [r for r in synth if r["source_id"] in src_map]

    # ---- 相似度
    refs = [src_map[r["source_id"]]["transcript"] for r in synth]
    texts = [r["transcript"] for r in synth]
    if args.sim_backend == "ngram":
        sims = np.array([char_ngram_jaccard(a, b) for a, b in zip(texts, refs)])
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(fc["embed_model"])
        sims = embed_similarity(model, texts, refs)

    # ---- atom 保持：源文的实词有多少还留在合成文里（粗代理）
    def atom_overlap(src, out):
        toks = set(src.replace("，", " ").replace("。", " ").split()) if detect_lang(src) == "en" \
            else set(c for c in src if "\u4e00" <= c <= "\u9fa5")
        if not toks:
            return 1.0
        return sum(1 for t in toks if t in out) / len(toks)

    # 相似度阈值：embedding 余弦和 n-gram Jaccard 不是一个量纲，必须分开设。
    # 用 0.55 去卡 Jaccard 会把 97% 的合格改写全丢掉（实测 3/150）。
    if args.sim_backend == "ngram":
        lo = args.min_sim if args.min_sim is not None else 0.15
        hi = args.max_sim if args.max_sim is not None else 0.95
    else:
        lo = args.min_sim if args.min_sim is not None else fc["min_similarity"]
        hi = args.max_sim if args.max_sim is not None else fc["max_similarity"]

    # C24：atom 控制臂会**故意**丢掉一部分原文词面，词面相似度阈值天然会把
    # 它刷掉（32/198）。因此 atom 臂改用尺度无关的"原子集合重合度"判据，
    # 词面相似度只记录、不设卡；可选再卡"实际命中数与目标 K 的偏差"。
    atom_set = args.atom_criterion == "atom-set"
    kept, dropped = [], {"sim": 0, "atom": 0, "empty": 0, "atom_jaccard": 0, "atom_dev": 0}
    for r, s, ref in zip(synth, sims, refs):
        if not (r["transcript"] or "").strip():
            dropped["empty"] += 1
            continue
        if not atom_set and not (lo <= s <= hi):
            dropped["sim"] += 1
            continue
        A, B = set(atom_hits(ref)), set(atom_hits(r["transcript"]))
        aj = len(A & B) / len(A | B) if (A | B) else 0.0
        if atom_set:
            if aj < args.min_atom_jaccard:
                dropped["atom_jaccard"] += 1
                continue
            k = r.get("atom_keep")
            if args.max_atom_dev >= 0 and k is not None and abs(len(B) - int(k)) > args.max_atom_dev:
                dropped["atom_dev"] += 1
                continue
        ov = atom_overlap(ref, r["transcript"])
        if not atom_set and fc.get("require_atom_preserve", True) and ov < args.min_atom_overlap:
            dropped["atom"] += 1
            continue
        r["_similarity"] = float(s)
        r["_atom_overlap"] = round(float(ov), 3)
        r["_atom_jaccard"] = round(float(aj), 3)
        kept.append(r)
    print(f"过滤：保留 {len(kept)}/{len(synth)}，丢弃 {dropped}")

    # ---- marker 分布匹配（合成 vs 真实）
    if kept:
        real_rates = marker_rates(list(src_map.values()), lang=None)
        synth_rates = marker_rates(kept, lang=None)
        ks, p = ks_stat(real_rates, synth_rates)
        print(f"marker 分布 KS={ks:.3f}, p={p:.4f} "
              f"({'通过' if p >= fc['marker_ks_p'] else '未通过，需调整预算'})")
        print("  真实: " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(real_rates.items()) if k in
                                     ("filler", "repetition", "vague_reference", "short_sentence")))
        print("  合成: " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(synth_rates.items()) if k in
                                     ("filler", "repetition", "vague_reference", "short_sentence")))

    sb = self_bleu([r["transcript"] for r in kept])
    print(f"self-BLEU={sb:.3f} (阈值 {fc['max_self_bleu']})")

    tag = f"_{args.out_tag}" if args.out_tag else ""
    out_path = paths["out_root"] / "exp1" / f"filtered_{'toy' if args.dry_run else ds}{tag}.jsonl"
    write_jsonl(kept, out_path)
    print(f"最终 {len(kept)} 条 -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_text_aug.yaml")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--sim-backend", choices=["embed", "ngram"], default="ngram",
                    help="embed 需要能下载 sentence-transformers 模型；ngram 离线可用")
    ap.add_argument("--min-atom-overlap", type=float, default=0.55)
    ap.add_argument("--gen", default=None, help="合成样本文件（默认 generated_<ds>_<scheme>.jsonl）")
    ap.add_argument("--out-tag", default="", help="输出文件名后缀")
    ap.add_argument("--min-sim", type=float, default=None, help="相似度下限（ngram 默认 0.15）")
    ap.add_argument("--max-sim", type=float, default=None, help="相似度上限（ngram 默认 0.95）")
    ap.add_argument("--atom-criterion", choices=["lexical", "atom-set"], default="lexical",
                    help="atom-set=用原子集合 Jaccard 代替词面相似度（C24，原子控制臂专用）")
    ap.add_argument("--min-atom-jaccard", type=float, default=0.5,
                    help="atom-set 判据下：源文/合成文原子集合 Jaccard 下限")
    ap.add_argument("--max-atom-dev", type=int, default=-1,
                    help="atom-set 判据下：实际命中数与 atom_keep 目标的最大偏差，-1=不卡")
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
