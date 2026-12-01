"""合成池 vs 真实语料的分布对齐报告（按 MoCA 分箱）。

用途：验收"增广是否真的把分布调到了真实的样子"，而不是只看总体均值。
总体均值会被分箱构成掩盖——本脚本按档位逐项对比 marker 与原子覆盖。

运行：
    python scripts/align_report.py --dataset tjuad_2_1 \
        --synth outputs/exp1/injected_para_partial.jsonl
    python scripts/align_report.py --dataset tjuad_2_1 --synth a.jsonl b.jsonl
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.io import read_jsonl
from src.data.atoms import atom_hits
from src.data.dataset import load_records
from src.data.markers import marker_rates, moca_band

KEYS = ("filler", "repetition", "short_sentence")


def main(args):
    real = [r for r in load_records(args.dataset)
            if r.get("moca") is not None and (r.get("transcript") or "").strip()]
    rb = defaultdict(list)
    for r in real:
        rb[moca_band(float(r["moca"]))[2]].append(r)
    r_rate = {lv: marker_rates(rs) for lv, rs in rb.items()}
    r_atom = {lv: float(np.mean([len(atom_hits(r["transcript"])) for r in rs]))
              for lv, rs in rb.items()}

    for path in args.synth:
        rows = [r for r in read_jsonl(path) if (r.get("transcript") or "").strip()]
        sb = defaultdict(list)
        for r in rows:
            lv = r.get("target_level")
            if lv is None:
                tm = r.get("target_moca")
                lv = moca_band(float(tm))[2] if tm is not None else 1
            sb[lv].append(r)
        print(f"\n=== {Path(path).name}  n={len(rows)} ===")
        head = "  lv   n  " + "  ".join(f"{k[:9]:>17}" for k in KEYS) + f"  {'atoms':>13}"
        print(head)
        errs = []
        for lv in sorted(sb):
            s = marker_rates(sb[lv])
            cells = []
            for k in KEYS:
                syn, rr = s.get(k, 0.0), r_rate.get(lv, {}).get(k, 0.0)
                cells.append(f"{syn:7.2f}/{rr:7.2f}")
                if rr > 0.2:
                    errs.append(abs(syn - rr) / rr)
            sa = float(np.mean([len(atom_hits(r["transcript"])) for r in sb[lv]]))
            ra = r_atom.get(lv, float("nan"))
            print(f"  {lv} {len(sb[lv]):4d}  " + "  ".join(f"{c:>17}" for c in cells)
                  + f"  {sa:5.2f}/{ra:5.2f}")
        print(f"  平均相对偏差（仅真值>0.2 的项）：{np.mean(errs):.2f}" if errs else "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--synth", nargs="+", required=True)
    main(ap.parse_args())
