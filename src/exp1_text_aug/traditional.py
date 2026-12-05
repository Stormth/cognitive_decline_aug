"""传统文本增广算子：复现 Hlédiková et al., Interspeech 2022 的文本侧做法。

论文里文本侧的算子有：随机删句、Mixup、EDA、复述(paraphrase)、上下文增广、德/俄回译；
报告的最好结果是 **SVM + 俄语回译 test acc ≈ 0.85**（其基线约 0.70）。
音频侧另有随机扰动/掩蔽/响度/噪声/音高/VTLP/位移/变速，我们已有 transforms.py 覆盖一部分。

这里实现**不依赖外部模型**的四个算子（回译需要 LLM，走 generate 那条路，单独跑）：
- del_sent   : 随机删句
- eda        : 同义词替换(WordNet) + 随机插入 + 随机交换 + 随机删除
- dup_phrase : 随机复制一个短语（Hlédiková 的"上下文增广"的廉价代理）
- mixup      : 两句拼接，权重给主句（文本 mixup 没有软标签，只能取主句标签，需注明）

为什么单独一个模块而不是塞进 LLM 生成：这两条路线在论文里的对比就是重点——
"传统增广 vs LLM/TTS 增广"，必须用同一套探针和同一套划分来比。

用法：
    python -m src.exp1_text_aug.traditional --dataset adress \
        --ops del_sent eda --factor 1.5 --out outputs/exp1/trad_eda.jsonl
"""
import argparse
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ..common.io import write_jsonl
from ..data.dataset import load_records

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"[A-Za-z']+")


def _rng(seed):
    return random.Random(seed)


# ------------------------------------------------------------------ 算子
def del_sent(text, rng, p=0.3):
    sents = [s for s in SENT_SPLIT.split(text.strip()) if s.strip()]
    if len(sents) <= 1:
        return text
    kept = [s for s in sents if rng.random() > p]
    if not kept:                       # 至少留一句，否则空文本
        kept = [rng.choice(sents)]
    return " ".join(kept)


def _synonyms(word, wn):
    out = set()
    for syn in wn.synsets(word):
        for lem in syn.lemmas():
            name = lem.name().replace("_", " ")
            if name.lower() != word.lower():
                out.add(name)
    return [w for w in out if " " not in w]


def eda(text, rng, alpha=0.1, wn=None):
    """EDA：同义词替换 / 随机插入 / 随机交换 / 随机删除，各以 alpha 概率触发。"""
    words = text.split()
    if len(words) < 4:
        return text
    out = list(words)

    # 1) 同义词替换
    if wn is not None:
        idxs = [i for i, w in enumerate(out) if WORD.fullmatch(w)]
        rng.shuffle(idxs)
        for i in idxs[: max(1, int(alpha * len(idxs)))]:
            syns = _synonyms(WORD.match(out[i]).group(0), wn)
            if syns:
                out[i] = rng.choice(syns)

    # 2) 随机交换
    if len(out) > 4 and rng.random() < alpha:
        i, j = rng.sample(range(len(out)), 2)
        out[i], out[j] = out[j], out[i]

    # 3) 随机插入（复制一个词）
    if rng.random() < alpha:
        i = rng.randrange(len(out))
        out.insert(i, out[i])

    # 4) 随机删除
    if len(out) > 6 and rng.random() < alpha:
        del out[rng.randrange(len(out))]

    return " ".join(out)


def dup_phrase(text, rng, n=3):
    """随机把一个 2–3 词的片段再重复一次（廉价版"上下文增广"）。"""
    words = text.split()
    if len(words) < n + 2:
        return text
    i = rng.randrange(len(words) - n)
    frag = words[i:i + n]
    return " ".join(words[:i + n] + frag + words[i + n:])


def mixup(text_a, text_b, rng):
    """文本 mixup：各取一半句子拼起来，标签取主句（占比 >0.5 的那一方）。

    Hlédiková 用特征级 mixup（有软标签）；我们没有软标签通道，
    只能退化成"标签取主句"，这一点必须在报告里注明。
    """
    sa = [s for s in SENT_SPLIT.split(text_a.strip()) if s.strip()]
    sb = [s for s in SENT_SPLIT.split(text_b.strip()) if s.strip()]
    if not sa:
        return text_b, 0.0
    if not sb:
        return text_a, 1.0
    ka = max(1, len(sa) // 2)
    kb = max(1, len(sb) // 2)
    merged = sa[:ka] + sb[:kb]
    rng.shuffle(merged)
    return " ".join(merged), ka / max(ka + kb, 1)


OPS = {"del_sent": None, "eda": None, "dup_phrase": None}


def build(recs, ops, factor, seed, wn=None):
    """生成增广池。factor=1.5 表示大约加 50% 条数。"""
    rng = _rng(seed)
    n_add = int(len(recs) * max(0.0, factor - 1.0))
    if n_add <= 0:
        return []
    out = []
    i = 0
    guard = 0
    while len(out) < n_add and guard < n_add * 30:
        guard += 1
        r = recs[i % len(recs)]
        op = ops[len(out) % len(ops)]
        txt = r["transcript"]
        if op == "del_sent":
            new = del_sent(txt, rng)
        elif op == "eda":
            new = eda(txt, rng, wn=wn)
        elif op == "dup_phrase":
            new = dup_phrase(txt, rng)
        else:
            continue
        if not new.strip() or new.strip() == txt.strip():
            i += 1
            continue
        out.append({**r,
                    "sample_id": f'{r["sample_id"]}__{op}_{len(out):04d}',
                    "source_id": r["sample_id"],
                    "transcript": new,
                    "aug_kind": op})
        i += 1
    return out


def main(args):
    recs = [r for r in load_records(args.dataset) if (r.get("transcript") or "").strip()]
    print(f"[data] {args.dataset} n={len(recs)}")

    wn = None
    if "eda" in args.ops:
        try:
            from nltk.corpus import wordnet as wn_mod
            wn = wn_mod
            print("[eda] 使用 WordNet 同义词")
        except Exception as e:
            print(f"[eda] WordNet 不可用（{type(e).__name__}），退化为 交换/插入/删除")

    rows = build(recs, args.ops, args.factor, args.seed, wn=wn)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(rows, args.out)
    print(f"[out] {len(rows)} 条（{args.ops}，{args.factor}×）-> {args.out}")
    if rows:
        print("  样例:", rows[0]["transcript"][:160])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adress")
    ap.add_argument("--ops", nargs="+", default=["del_sent"], choices=list(OPS))
    ap.add_argument("--factor", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
