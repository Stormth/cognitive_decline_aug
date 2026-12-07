"""把 LSLP 生成结果整理成两个增广池（DECT 式）。

- `lslp_preserved.jsonl`：标签保持（同类别换表述），标签 = 源标签
- `lslp_both.jsonl`：标签保持 + 标签切换（反事实最小对立对），
  切换样本的标签取 1 - 源标签（这正是 DECT 的"标签切换生成"）

QC（都是实测出来的坑）：
- 语言污染：`--lang en` 下仍有 ~1.5% 输出中文（ADReSSo 是英文语料）→ 丢弃
- 过短：len_ratio < 0.2 或 < 40 字符 → 丢弃
- 生成器输出里 **没有 target_label 字段**，只有 target_level，
  所以标签必须在这里按 mode 推回来（别指望记录自带）

用法：
    python scripts/build_lslp_pools.py
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.io import write_jsonl

CJK = re.compile(r"[\u4e00-\u9fff]")


def is_bad(r, min_ratio=0.2, min_chars=40):
    t = r.get("transcript") or ""
    if len(t) < min_chars:
        return "short"
    if len(CJK.findall(t)) / max(len(t), 1) > 0.1:
        return "cjk"
    if (r.get("len_ratio") or 0) < min_ratio:
        return "len_ratio"
    return None


def main(args):
    rows = [json.loads(l) for l in open(args.gen, encoding="utf-8")]
    kept, dropped = [], Counter()
    for i, r in enumerate(rows):
        why = is_bad(r)
        if why:
            dropped[why] += 1
            continue
        src = int(r["label"])
        tgt = src if r["mode"] == "label_preserved" else 1 - src
        kept.append({
            "sample_id": "{}__lslp{:03d}".format(r["source_id"], i),
            "source_id": r["source_id"],
            "speaker": r.get("speaker"),
            "label": tgt,
            "transcript": r["transcript"],
            "aug_kind": r["mode"],
            "len_ratio": r.get("len_ratio"),
        })

    pres = [r for r in kept if r["aug_kind"] == "label_preserved"]
    out_dir = Path(args.out_dir)
    write_jsonl(pres, out_dir / "lslp_preserved.jsonl")
    write_jsonl(kept, out_dir / "lslp_both.jsonl")
    print(f"[gen] {len(rows)} 条，丢弃 {dict(dropped)}，可用 {len(kept)}")
    print(f"[pool] preserved={len(pres)} labels={dict(Counter(r['label'] for r in pres))}")
    print(f"[pool] both={len(kept)} labels={dict(Counter(r['label'] for r in kept))}")
    print(f"[out] {out_dir/'lslp_preserved.jsonl'} / {out_dir/'lslp_both.jsonl'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="outputs/exp1/generated_adresso_lslp_label.jsonl")
    ap.add_argument("--out-dir", default="outputs/exp1")
    main(ap.parse_args())
