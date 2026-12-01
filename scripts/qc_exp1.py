"""Exp1 生成质量体检：不训练模型，只看合成样本"像不像真的"。

检查五件事（对应备忘 12.3 的过滤标准）：
1. **事实保持**：与源文的字符/词重合度（代理 atom 保持）
2. **长度**：合成/源文长度比分布（应集中在 0.8–1.2）
3. **标记分布**：合成 vs 真实，按 MoCA 分档对比每百字 marker 率
4. **诊断词泄漏**：合成文本里出现"痴呆/阿尔茨海默/MCI"的比例（必须为 0）
5. **多样性**：self-BLEU 与重复样本率

运行：
    python scripts/qc_exp1.py --dataset tjuad_2_1
    python scripts/qc_exp1.py --gen outputs/exp1/generated_tjuad_2_1_moca.jsonl
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_paths                      # noqa: E402
from src.common.io import read_jsonl                          # noqa: E402
from src.data.dataset import load_records                     # noqa: E402
from src.data.markers import extract_markers, marker_rates, moca_band  # noqa: E402

DIAG_WORDS = ["痴呆", "阿尔茨海默", "阿尔兹海默", "认知障碍", "认知症", "失智", "MCI", "健忘症"]


def char_overlap(src, out):
    """源文汉字有多少比例出现在合成文里（顺序无关的粗代理）。"""
    s = {c for c in src if "\u4e00" <= c <= "\u9fa5"}
    if not s:
        return 1.0
    o = {c for c in out if "\u4e00" <= c <= "\u9fa5"}
    return len(s & o) / len(s)


def self_bleu(texts, n=4):
    if len(texts) < 2:
        return 0.0
    def grams(t):
        t = "".join(t.split())
        return {t[i:i + n] for i in range(max(len(t) - n + 1, 1))}
    gs = [grams(t) for t in texts]
    scores = []
    for i, gi in enumerate(gs):
        others = set().union(*(g for j, g in enumerate(gs) if j != i))
        if gi:
            scores.append(len(gi & others) / len(gi))
    return float(np.mean(scores)) if scores else 0.0


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def main(args):
    paths = load_paths()
    gen_path = Path(args.gen) if args.gen else (
        paths["out_root"] / "exp1" / f"generated_{args.dataset}_moca.jsonl")
    rows = read_jsonl(gen_path)
    real = {r["sample_id"]: r for r in load_records(args.dataset)}
    print(f"[读取] 合成 {len(rows)} 条 <- {gen_path.name}；真实 {len(real)} 条")

    # 1) 事实保持 + 长度
    overlaps, ratios, missing = [], [], 0
    for r in rows:
        src = real.get(r.get("source_id"), {}).get("transcript")
        if not src:
            missing += 1
            continue
        overlaps.append(char_overlap(src, r["transcript"]))
        ratios.append(len(r["transcript"]) / max(len(src), 1))
    print(f"\n[事实保持] 字符覆盖率 mean={np.mean(overlaps):.3f} "
          f"p10={pct(overlaps,10):.3f} p50={pct(overlaps,50):.3f}  "
          f"(源文缺失 {missing} 条)")
    print(f"[长度] 比值 mean={np.mean(ratios):.2f} p10={pct(ratios,10):.2f} "
          f"p50={pct(ratios,50):.2f} p90={pct(ratios,90):.2f}  "
          f"越界(<0.5 或 >2)={sum(1 for x in ratios if x < 0.5 or x > 2)}/{len(ratios)}")

    # 2) 诊断词泄漏
    leak = [r for r in rows if any(w in r["transcript"] for w in DIAG_WORDS)]
    print(f"[诊断词泄漏] {len(leak)}/{len(rows)} 条"
          + (f"  例：{leak[0]['transcript'][:60]}" if leak else "  ✅"))

    # 3) 标记分布：按目标档对比合成 vs 真实同档
    print("\n[标记率 / 每 100 字]  合成 vs 真实（同 MoCA 档）")
    by_lv = defaultdict(list)
    for r in rows:
        by_lv[r.get("target_level", 1)].append(r)
    real_by_lv = defaultdict(list)
    for r in real.values():
        if r.get("moca") is not None:
            real_by_lv[moca_band(float(r["moca"]))[2]].append(r)
    keys = ["filler", "repetition", "short_sentence", "vague_reference"]
    print("  lv  n_syn  " + "  ".join(f"{k[:8]:>8}" for k in keys))
    for lv in sorted(by_lv):
        s_rate = marker_rates(by_lv[lv], lang=None)
        r_rate = marker_rates(real_by_lv.get(lv, []), lang=None) if real_by_lv.get(lv) else {}
        cells = []
        for k in keys:
            s = s_rate.get(k, 0.0)
            rr = r_rate.get(k, float("nan"))
            cells.append(f"{s:4.1f}/{rr:4.1f}")
        print(f"  {lv}   {len(by_lv[lv]):4d}  " + "  ".join(f"{c:>12}" for c in cells))

    # 4) 原子覆盖（决策 8 的主控制轴）：合成 vs 真实同档
    print("\n[原子覆盖]  合成 vs 真实（同 MoCA 档，11 个图内要素的命中数）")
    from src.data.atoms import atom_hits
    syn_atoms = [len(atom_hits(r["transcript"])) for r in rows]
    print("  lv  n_syn   syn   real")
    for lv in sorted(by_lv):
        real_lv = real_by_lv.get(lv, [])
        s = np.mean([len(atom_hits(r["transcript"])) for r in by_lv[lv]])
        rr = np.mean([len(atom_hits(r["transcript"])) for r in real_lv]) if real_lv else float("nan")
        print(f"  {lv}   {len(by_lv[lv]):4d}  {s:5.2f}  {rr:5.2f}")
    # 单条级偏差：目标 K 与实际命中数之差（只有指定了 --atom-keep 的样本才有）
    have_k = [r for r in rows if r.get("atom_keep")]
    if have_k:
        dev = [abs(len(atom_hits(r["transcript"])) - r["atom_keep"]) for r in have_k]
        print(f"  |实际-目标K| mean={np.mean(dev):.2f}  "
              f"落在 ±1 内 {sum(1 for x in dev if x <= 1)}/{len(dev)}")

    # 5) 多样性
    texts = [r["transcript"] for r in rows]
    uniq = len(set(texts))
    print(f"\n[多样性] self-BLEU={self_bleu(texts):.3f}  完全重复={len(texts)-uniq}/{len(texts)}")

    # 6) 模式/类别分布
    print(f"[分布] mode={dict(Counter(r['mode'] for r in rows))} "
          f"label={dict(Counter(r['label'] for r in rows))}")
    plan_missing = sum(1 for r in rows if not r.get("atoms"))
    print(f"[CoTAM] atoms 缺失 {plan_missing}/{len(rows)} 条（模型没按 JSON 返回，已退化为纯文本）")

    out = {"n": len(rows), "char_overlap_mean": float(np.mean(overlaps)),
           "ratio_mean": float(np.mean(ratios)), "leak": len(leak),
           "self_bleu": self_bleu(texts), "unique": uniq,
           "atoms_mean": float(np.mean(syn_atoms)) if syn_atoms else None,
           "atoms_real_mean": float(np.mean([len(atom_hits(r["transcript"]))
                                             for r in real.values()]))}
    if args.json:
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n写入 {args.json}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--gen", default=None)
    ap.add_argument("--json", default=None)
    main(ap.parse_args())
