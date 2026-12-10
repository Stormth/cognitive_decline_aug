"""A2 · 改写幅度剂量-反应：长度比 0.9/0.8/0.7 -> ΔAUC / ΔMAE。

假设（C20）：增广伤害由"离源文多远"驱动，越保守越安全。
做法：每个长度比各生成一批（同一 prompt，只改目标长度跨度），
用与主分析完全相同的 5 折×5 重复 speaker 分组 CV + 逐折配对 Wilcoxon，
比较同一 factor 下各档相对 none 的差值，并检验 Δ 与长度比的单调性。

用法：
    python -m scripts.length_dose_response --dataset tjuad_2_1 --target binary \
        --specs 0.9=outputs/exp1/generated_tjuad_2_1_a2r09_moca.jsonl \
                0.8=outputs/exp1/generated_tjuad_2_1_a2r08_moca.jsonl \
                0.7=outputs/exp1/generated_tjuad_2_1_a2r07_moca.jsonl \
        --factor 1.25 --out outputs/exp1/length_dose_response.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ablate_cv as ac  # noqa: E402
from src.exp1_text_aug.evaluate import _y  # noqa: E402


def main(args):
    from src.data.dataset import load_records

    recs = [r for r in load_records(args.dataset) if (r.get("transcript") or "").strip()]
    if args.target == "moca":
        recs = [r for r in recs if r.get("moca") is not None]
    for r in recs:
        r.setdefault("label_bin", 0 if int(r.get("label", 0)) == 0 else 1)
    groups = [r.get("speaker") or r["sample_id"] for r in recs]
    y = np.array([_y(r, args.target) for r in recs])
    clf_kw = {"C": args.clf_c, "max_features": args.max_features,
              "min_df": args.min_df, "vec": args.vec}
    cols = ["accuracy", "mcc", "auc"] if args.target != "moca" else ["mae", "rmse", "spearman"]

    # none 臂没有倍数维度，只在 1.0 定义（与 ablate_cv 一致：所有臂对齐同一物理基线）
    base_pooled, base_folds = ac.run_arm(
        recs, y, groups, None, args.target, [1.0],
        args.folds, args.repeats, args.seed, dup=False, clf_kw=clf_kw)
    base = base_folds[1.0]
    print(f"[base] n={len(recs)} " + "  ".join(
        f"{c}={base_pooled[1.0][c][0]:.3f}" for c in cols))

    rows = []
    for spec in args.specs:
        ratio_s, path = spec.split("=", 1)
        ratio = float(ratio_s)
        pool = ac.load_pool(path, args.target)
        actual = [float(r["len_ratio"]) for r in pool if r.get("len_ratio", 0) > 0]
        actual_ratio = float(np.mean(actual)) if actual else ratio
        pooled, folds = ac.run_arm(
            recs, y, groups, pool, args.target, [args.factor],
            args.folds, args.repeats, args.seed, dup=False, clf_kw=clf_kw)
        if args.factor not in pooled:
            print(f"[ratio {ratio:.2f}] pool={len(pool)} 在 {args.factor}× 下无定义"
                  f"（训练折可用池不足），跳过")
            continue
        arm = folds[args.factor]
        st = ac.paired_vs(base, arm, cols)
        row = {"ratio": ratio, "actual_ratio": round(actual_ratio, 3),
               "n_pool": len(pool), "path": path,
               "pooled": {c: pooled[args.factor][c] for c in cols},
               "paired": {c: {"delta": st[c][0], "p": st[c][1], "n": st[c][2]}
                          for c in cols if c in st}}
        rows.append(row)
        print(f"[ratio {ratio:.2f} -> actual {actual_ratio:.2f}] pool={len(pool)}  " + "  ".join(
            f"Δ{c}={st[c][0]:+.3f}(p={st[c][1]:.3f})" for c in cols if c in st))

    rows.sort(key=lambda r: r["actual_ratio"])
    trend = {}
    if len(rows) >= 3:
        from scipy.stats import spearmanr
        for c in cols:
            d = [r["paired"][c]["delta"] for r in rows if c in r["paired"]]
            if len(d) < 3:
                continue
            rho, p = spearmanr([r["actual_ratio"] for r in rows], d)
            trend[c] = {"rho": float(rho), "p": float(p)}
            print(f"[剂量-反应] {c}: rho(actual_ratio, Δ{c})={rho:+.3f} p={p:.3f}"
                  + ("  单调!" if p < 0.05 else ""))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"dataset": args.dataset, "target": args.target, "factor": args.factor,
             "folds": args.folds, "repeats": args.repeats, "n": len(recs),
             "base": {c: base_pooled[1.0][c] for c in cols},
             "trend": trend, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--target", default="binary", choices=["binary", "label", "moca"])
    ap.add_argument("--specs", nargs="+", required=True,
                    help="ratio=path，例如 0.8=outputs/exp1/generated_...jsonl")
    ap.add_argument("--factor", type=float, default=1.25)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vec", default="char", choices=["char", "word"])
    ap.add_argument("--clf-c", type=float, default=1.0)
    ap.add_argument("--max-features", type=int, default=50000)
    ap.add_argument("--min_df", type=int, default=2)
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
