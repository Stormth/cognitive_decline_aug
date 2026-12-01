"""增广消融：重复分组交叉验证（全量样本），替代"71 人测试集只评一次"的主分析。

为什么必须换协议（README C14）：
- TJU-AD task_2_1 官方 test 只有 71 人，二分类 acc≈0.70 时标准误 ≈ sqrt(.7*.3/71) ≈ 5.4pp。
  增广带来的 2–3pp 差异在统计上不可分辨，任何"提升/下降"都可能只是抽样噪声。
- 全量 388 人做 5 折 × 5 次重复，pooled 指标的 SE 约 1pp，才能看见 2pp 级别的效应。

协议要点（与 evaluate.py 一致，不能松）：
1. 按 **speaker** 分组切折，同一说话人不跨折；
2. 合成样本按 `source_id` 溯源到母本说话人，**只允许进入该说话人所在训练折**，
   否则等于把验证折的内容泄漏进训练；
3. 倍数扫描在同一份 CV 上做（报告全部倍数，不只报最优）；
4. `dup` 臂 = 在折内复制训练样本到同样条数，用来隔离"只是数据变多"与"增广质量"。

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


def run_arm(recs, y, groups, synth, target, factors, folds, repeats, seed0,
            arm_name, dup=False):
    """返回 {(factor): metrics}，指标是各次重复 pooled 后的均值与标准差。"""
    from sklearn.model_selection import StratifiedGroupKFold

    per_rep = {f: [] for f in factors}
    by_spk = pool_by_speaker(synth) if synth else {}

    for rep in range(repeats):
        skf = StratifiedGroupKFold(n_splits=folds, shuffle=True,
                                   random_state=seed0 + rep)
        pooled = {f: {"y": [], "p": [], "prob": []} for f in factors}
        for tr_idx, va_idx in skf.split(recs, y, groups):
            tr = [recs[i] for i in tr_idx]
            va = [recs[i] for i in va_idx]
            tr_spk = {r.get("speaker") or r["sample_id"] for r in tr}
            # 合成池：只取母本说话人在本训练折里的
            avail = [r for sp, rows in by_spk.items() if sp in tr_spk for r in rows]

            for f in factors:
                n_add = int(len(tr) * max(0.0, f - 1.0))
                if dup:
                    add = list(tr) * (n_add // max(len(tr), 1) + 1)
                    add = add[:n_add]
                elif n_add <= 0:
                    add = []
                elif n_add > len(avail):
                    add = None          # 池子不够，这个倍数在本折无定义
                else:
                    add = sample_synth(avail, n_add, seed0 + 100 * rep, target)
                if add is None:
                    continue
                pred, prob, _ = fit_predict(tr + add, va, target, seed=seed0)
                pooled[f]["y"].extend([_y(r, target) for r in va])
                pooled[f]["p"].extend(np.asarray(pred).tolist())
                if prob is not None:
                    pooled[f]["prob"].extend(np.asarray(prob).tolist())

        for f in factors:
            d = pooled[f]
            if not d["y"]:
                continue
            yy = np.array(d["y"])
            pp = np.array(d["p"])
            pr = np.array(d["prob"]) if len(d["prob"]) == len(d["y"]) else None
            met = (reg_metrics(yy, pp) if target == "moca"
                   else bin_metrics(yy, pp, pr))
            per_rep[f].append(met)

    out = {}
    for f, mets in per_rep.items():
        if not mets:
            continue
        keys = mets[0].keys()
        out[f] = {k: (float(np.mean([m[k] for m in mets])),
                      float(np.std([m[k] for m in mets]))) for k in keys}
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

    arms = [("none", None, False), ("dup", None, True)]
    for spec in (args.synth or []):
        name, path = spec.split("=", 1)
        pool = load_pool(path, args.target)
        arms.append((name, pool, False))
        print(f"[pool] {name}: {len(pool)} 条  ({Path(path).name})")

    table = {}
    for name, pool, dup in arms:
        res = run_arm(recs, y, groups, pool, args.target, args.factors,
                      args.folds, args.repeats, args.seed, name, dup=dup)
        table[name] = {str(k): v for k, v in res.items()}

    key = "mae" if args.target == "moca" else "accuracy"
    metric_cols = ["accuracy", "mcc", "auc"] if args.target != "moca" else ["mae", "rmse", "spearman"]
    print(f"\n=== {args.dataset} / {args.target} / {args.folds}折×{args.repeats}重复 ===")
    print(f"{'arm':10} {'factor':>7} " + "  ".join(f"{c:>16}" for c in metric_cols))
    for name, _, _ in arms:
        for f in args.factors:
            cell = table[name].get(str(f))
            if not cell:
                print(f"{name:10} {f:7.2f} " + "  ".join(f"{'—':>16}" for _ in metric_cols))
                continue
            vals = "  ".join(f"{cell[c][0]:.3f}±{cell[c][1]:.3f}".rjust(16) for c in metric_cols)
            print(f"{name:10} {f:7.2f} {vals}")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"dataset": args.dataset, "target": args.target, "folds": args.folds,
             "repeats": args.repeats, "n": len(recs), "table": table},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[out] {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--target", default="binary", choices=["label", "binary", "moca"])
    ap.add_argument("--synth", nargs="*", default=[], help="name=path 形式的合成池，可多个")
    ap.add_argument("--factors", type=float, nargs="+", default=[1.0, 1.5, 2.0])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
