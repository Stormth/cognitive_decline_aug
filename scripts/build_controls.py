"""对照池：判断"增广增益"是不是只来自"数据变多"。

DECT 式的 LSLP 增益（+3.9pp）必须排除两个最廉价的替代解释：
1. `dup`  —— 把真实训练文本原样复制 N 条。若同样提点，说明增益只是"样本数"，
   与生成内容无关（BERT 微调对 166 条严重欠拟合，多一条就多一条梯度）。
2. `shuf` —— 把真实文本的词序/句序打乱。保留词表与长度、破坏结构与语义。
   若同样提点，说明模型只用到了词袋/长度信息，LSLP 的"结构化生成"没有贡献。

两者都用与 `lslp_preserved` **完全相同的条数**（默认 163），
保证三臂之间唯一的差别是"文本从哪来"。

用法：
    python scripts/build_controls.py --n 163
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.io import read_jsonl, write_jsonl
from src.data.dataset import load_records

SENT = __import__("re").compile(r"(?<=[.!?])\s+")


def main(args):
    base = read_jsonl(args.pool)                  # 参照：lslp_preserved 池
    n = args.n or len(base)
    src_ids = [r["source_id"] for r in base]

    recs = {r["sample_id"]: r for r in load_records(args.dataset)}
    train = [recs[i] for i in src_ids if i in recs]
    if len(train) < len(src_ids):
        print(f"[warn] {len(src_ids) - len(train)} 条源记录缺失（split 变动？）")
    print(f"[pool] 参照 {len(base)} 条，源记录 {len(train)} 条")

    rng = random.Random(args.seed)
    dup, shuf = [], []
    for i in range(n):
        r = train[i % len(train)]
        dup.append({"sample_id": "{}__dup{:03d}".format(r["sample_id"], i),
                    "source_id": r["sample_id"], "speaker": r.get("speaker"),
                    "label": int(r["label"]), "transcript": r["transcript"],
                    "aug_kind": "dup"})

        # 打乱：先按句打乱，再按词打乱（两级都做，确保结构彻底失效）
        sents = [s for s in SENT.split(r["transcript"].strip()) if s.strip()]
        rng.shuffle(sents)
        words = " ".join(sents).split()
        rng.shuffle(words)
        shuf.append({"sample_id": "{}__shuf{:03d}".format(r["sample_id"], i),
                     "source_id": r["sample_id"], "speaker": r.get("speaker"),
                     "label": int(r["label"]), "transcript": " ".join(words),
                     "aug_kind": "shuffle"})

    out = Path(args.out_dir)
    write_jsonl(dup, out / "ctrl_dup.jsonl")
    write_jsonl(shuf, out / "ctrl_shuffle.jsonl")
    print(f"[out] dup={len(dup)} shuf={len(shuf)} -> {out}")
    print("  打乱样例:", shuf[0]["transcript"][:120])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adresso")
    ap.add_argument("--pool", default="outputs/exp1/lslp_preserved.jsonl")
    ap.add_argument("--out-dir", default="outputs/exp1")
    ap.add_argument("--n", type=int, default=None, help="默认与参照池等长")
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
