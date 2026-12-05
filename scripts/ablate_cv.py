"""增广消融：重复分组交叉验证（全量样本），替代"71 人测试集只评一次"的主分析。

为什么必须换协议（README C14）：
- TJU-AD task_2_1 官方 test 只有 71 人，二分类 acc≈0.70 时标准误 ≈ sqrt(.7*.3/71) ≈ 5.4pp。
  增广带来的 2–3pp 差异在统计上不可分辨，任何"提升/下降"都可能只是抽样噪声。
  实测：v1 在官方划分上 +2.8pp，在 5×5 分组 CV 上变成 **−1.1pp**。
- 全量 345 人做 5 折 × 5 次重复，pooled 指标的重复间标准差约 0.4–2pp，
  才能看见 2pp 级别的效应。

协议要点（不能松）：
1. 按 **speaker** 分组切折，同一说话人不跨折；
2. 合成样本按 `source_id` 溯源到母本说话人，**只允许进入该说话人所在训练折**，
   否则等于把验证折的内容泄漏进训练；
3. 倍数全报告，不只报最优（避免"从 4 个倍数里挑最好的"这种隐性多重比较）；
4. `dup` 臂 = 折内复制训练样本到同条数，用来隔离"只是数据变多"与"增广质量"；
5. 显著性用**逐折配对**（arm 与 none 共享同一折），Wilcoxon signed-rank。

运行：
    python scripts/ablate_cv.py --dataset tjuad_2_1 --target binary \
        --synth v1=outputs/exp1/filtered_tjuad_2_1.jsonl \
                v3=outputs/exp1/filtered_tjuad_2_1_v3.jsonl
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.io import read_jsonl
from src.common.metrics import bin_metrics, reg_metrics
from src.exp1_text_aug.evaluate import _y, fit_predict, sample_synth


def load_pool(path, target):
    rows = read_jsonl(path)
    rows = [r for r in rows if (r.get("transcript") or "").strip()]
    if target == "moca":
        for r in rows:
            if r.get("target_moca") is not None and r.get("moca") is None:
                r["moca"] = r["target_moca"]
        rows = [r for r in rows if r.get("moca") is not None]
    return rows


def pool_by_speaker(pool):
    by = defaultdict(list)
    for r in pool:
        by[r.get("speaker") or r.get("source_id")].append(r)
    return by


def _metrics(y, pred, prob, target):
    return (reg_metrics(y, pred) if target == "moca"
            else bin_metrics(y, pred, prob))


def run_arm(recs, y, groups, synth, target, factors, folds, repeats, seed, dup=False,
            clf_kw=None):
    """跑一个臂。

    返回 (pooled, per_fold)：
      pooled  : {factor: {metric: (mean, std)}}  —— 各次重复 pooled 后的均值/标准差
      per_fold: {factor: [metric dict, ...]}    —— 逐折指标，用于配对检验
    """
    from sklearn.model_selection import StratifiedGroupKFold

    pooled_rep = {f: [] for f in factors}
    per_fold = {f: [] for f in factors}
    by_spk = pool_by_speaker(synth) if synth else {}

    for rep in range(repeats):
        skf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed + rep)
        acc = {f: {"y": [], "p": [], "prob": []} for f in factors}
        for tr_idx, va_idx in skf.split(recs, y, groups):
            tr = [recs[i] for i in tr_idx]
            va = [recs[i] for i in va_idx]
            tr_spk = {r.get("speaker") or r["sample_id"] for r in tr}
            avail = [r for sp, rows in by_spk.items() if sp in tr_spk for r in rows]
            y_va = np.array([_y(r, target) for r in va])

            for f in factors:
                n_add = int(len(tr) * max(0.0, f - 1.0))
                if dup:
                    add = (list(tr) * (n_add // max(len(tr), 1) + 1))[:n_add]
                elif n_add <= 0:
                    add = []
                elif n_add > len(avail):
                    add = None          # 池子不够，这个倍数在本折无定义
                else:
                    add = sample_synth(avail, n_add, seed + 100 * rep, target)
                if add is None:
                    continue
                pred, prob, _ = fit_predict(tr + add, va, target, seed=seed,
                                            **(clf_kw or {}))
                pred = np.asarray(pred)
                acc[f]["y"].extend(y_va.tolist())
                acc[f]["p"].extend(pred.tolist())
                if prob is not None:
                    acc[f]["prob"].extend(np.asarray(prob).tolist())
                if len(np.unique(y_va)) > 1:
                    per_fold[f].append(_metrics(y_va, pred, prob, target))

        for f in factors:
            d = acc[f]
            if not d["y"]:
                continue
            pr = np.array(d["prob"]) if len(d["prob"]) == len(d["y"]) else None
            pooled_rep[f].append(_metrics(np.array(d["y"]), np.array(d["p"]), pr, target))

    pooled = {}
    for f, mets in pooled_rep.items():
        if not mets:
            continue
        pooled[f] = {k: (float(np.mean([m[k] for m in mets])),
                         float(np.std([m[k] for m in mets]))) for k in mets[0]}
    return pooled, per_fold


def paired_vs(base, arm, keys):
    """逐折配对：arm 与 base 在同一折上的指标差，Wilcoxon signed-rank。"""
    from scipy.stats import wilcoxon
    n = min(len(base), len(arm))
    out = {}
    for k in keys:
        a = np.array([m[k] for m in arm[:n]], float)
        b = np.array([m[k] for m in base[:n]], float)
        d = a - b
        if not np.any(np.isfinite(d)) or np.allclose(d, 0):
            out[k] = (0.0, 1.0, n)
            continue
        try:
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        except ValueError:
            p = 1.0
        out[k] = (float(np.mean(d)), p, n)
    return out


def main(args):
    from src.data.dataset import load_records

    recs = [r for r in load_records(args.dataset) if (r.get("transcript") or "").strip()]
    if args.target == "moca":
        recs = [r for r in recs if r.get("moca") is not None]
    for r in recs:
        r.setdefault("label_bin", 0 if int(r.get("label", 0)) == 0 else 1)
    groups = [r.get("speaker") or r["sample_id"] for r in recs]
    y = np.array([_y(r, args.target) for r in recs])
    print(f"[data] {args.dataset} n={len(recs)} speakers={len(set(groups))} "
          f"pos_rate={y.mean():.3f}")

    clf_kw = {"C": args.clf_c, "max_features": args.max_features,
              "min_df": args.min_df, "vec": args.vec}
    print(f"[clf] {clf_kw}")

    arms = [("none", None, False), ("dup", None, True)]
    for spec in (args.synth or []):
        name, path = spec.split("=", 1)
        pool = load_pool(path, args.target)
        arms.append((name, pool, False))
        print(f"[pool] {name}: {len(pool)} 条  ({Path(path).name})")

    table, folds_of = {}, {}
    for name, pool, dup in arms:
        pooled, per_fold = run_arm(recs, y, groups, pool, args.target, args.factors,
                                   args.folds, args.repeats, args.seed, dup=dup,
                                   clf_kw=clf_kw)
        table[name] = {str(k): v for k, v in pooled.items()}
        folds_of[name] = per_fold

    cols = ["accuracy", "mcc", "auc"] if args.target != "moca" else ["mae", "rmse", "spearman"]
    print(f"\n=== {args.dataset} / {args.target} / {args.folds}折×{args.repeats}重复 ===")
    print(f"{'arm':10} {'factor':>7} " + "  ".join(f"{c:>16}" for c in cols))
    for name, _, _ in arms:
        for f in args.factors:
            cell = table[name].get(str(f))
            if not cell:
                print(f"{name:10} {f:7.2f} " + "  ".join(f"{'—':>16}" for _ in cols))
                continue
            vals = "  ".join(f"{cell[c][0]:.3f}±{cell[c][1]:.3f}".rjust(16) for c in cols)
            print(f"{name:10} {f:7.2f} {vals}")

    # ---- 逐折配对检验（vs none@1.0；none 没有倍数维度，所有臂都对齐同一物理基线）
    print(f"\n=== 配对差（vs none@1.0，逐折 Wilcoxon）===")
    print(f"{'arm':10} {'factor':>7} " + "  ".join(f"{'Δ'+c:>20}" for c in cols))
    sig = {}
    base_folds = folds_of["none"].get(1.0, [])
    for name, _, _ in arms:
        if name == "none":
            continue
        for f in args.factors:
            if f == 1.0 and name != "dup":
                continue          # 1.0× 就是基线本身
            armf = folds_of[name].get(f, [])
            if not base_folds or not armf:
                continue
            st = paired_vs(base_folds, armf, [c for c in cols if c in base_folds[0]])
            cells = []
            for c in cols:
                if c not in st:
                    cells.append(f"{'—':>20}")
                    continue
                d, p, n = st[c]
                star = "*" if p < 0.05 else ""
                cells.append(f"{d:+.3f} p={p:.3f}{star}".rjust(20))
            print(f"{name:10} {f:7.2f} " + "  ".join(cells))
            sig[f"{name}@{f}"] = {c: st[c] for c in st}

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"dataset": args.dataset, "target": args.target, "folds": args.folds,
             "repeats": args.repeats, "n": len(recs), "table": table,
             "paired_vs_none": sig}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[out] {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--target", default="binary", choices=["label", "binary", "moca"])
    ap.add_argument("--synth", nargs="*", default=[], help="name=path 形式的合成池，可多个")
    ap.add_argument("--factors", type=float, nargs="+", default=[1.0, 1.25, 1.5])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vec", default="char", choices=["char", "word"],
                    help="char=中文默认；word=与英文艺文对齐")
    ap.add_argument("--clf-c", type=float, default=1.0, help="LinearSVC 的 C")
    ap.add_argument("--max-features", type=int, default=50000)
    ap.add_argument("--min-df", type=int, default=2)
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
