"""P3 · TJU-AD 四任务聚合（首轮：多视图融合 vs 单任务）。

同一被试有 4 个任务（自我介绍 + 3 个图片描述），标签/MoCA 一致。
本脚本比较三种用法，全部在**同一批 common speakers**上做 speaker 分组 CV：

- single_<task> : 只用某一个任务的 TF-IDF+LinearSVC 决策分数
- concat        : 4 段转录拼成一篇文档，再训一个分类器
- ensemble      : 4 个任务各自训分类器，决策分数按训练折 z-score 后等权平均

用法：
    python -m scripts.multitask_aggregate --target binary \
        --out outputs/exp0/multitask_agg_binary.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.metrics import bin_metrics, reg_metrics  # noqa: E402
from src.exp1_text_aug.evaluate import make_vec, _y  # noqa: E402

TASKS = ["tjuad_1", "tjuad_2_1", "tjuad_2_2", "tjuad_2_3"]


def load_views(dataset_prefix="tjuad"):
    from src.data.dataset import load_records

    by_spk = {}
    for t in TASKS:
        for r in load_records(t):
            by_spk.setdefault(str(r["speaker"]), {})[t] = r
    common = [k for k, v in by_spk.items() if all(t in v for t in TASKS)]
    views = {t: [] for t in TASKS}
    metas = []
    for k in common:
        row = by_spk[k]
        for t in TASKS:
            views[t].append(row[t].get("transcript") or "")
        metas.append(row[TASKS[0]])
    return common, views, metas


def zscore(s, ref):
    mu, sd = float(np.mean(ref)), float(np.std(ref) + 1e-9)
    return (s - mu) / sd


def fit_view(texts_tr, ytr, texts_va, C, max_features, min_df, vec, target="binary"):

    vz = make_vec(max_features=max_features, min_df=min_df, vec=vec)
    Xtr = vz.fit_transform(texts_tr)
    Xva = vz.transform(texts_va)
    if target == "moca":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xva)
    from sklearn.svm import LinearSVC
    clf = LinearSVC(C=C, dual=True, max_iter=8000).fit(Xtr, ytr)
    s_tr = clf.decision_function(Xtr)
    s_va = clf.decision_function(Xva)
    return zscore(s_va, s_tr)


def main(args):
    from sklearn.model_selection import KFold, StratifiedKFold
    from scipy.stats import wilcoxon

    common, views, metas = load_views()
    y = np.array([_y(m, args.target) for m in metas])
    print(f"[data] common speakers={len(common)}  labels={dict(zip(*np.unique(y, return_counts=True)))}")

    arms = [f"single_{t}" for t in TASKS] + ["concat", "ensemble"]
    fold_scores = {a: [] for a in arms}
    pooled = {a: {"y": [], "s": []} for a in arms}

    def met(yv, ss):
        if args.target == "moca":
            return reg_metrics(yv, ss)
        return bin_metrics(yv, (ss > 0).astype(int), ss)

    for rep in range(args.repeats):
        if args.target == "moca":
            kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed + rep)
            splits = kf.split(np.zeros(len(y)))
        else:
            skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + rep)
            splits = skf.split(np.zeros(len(y)), y)
        for tr, va in splits:
            ytr, yva = y[tr], y[va]
            scores = {}
            for t in TASKS:
                tx = views[t]
                scores[t] = fit_view([tx[i] for i in tr], ytr, [tx[i] for i in va],
                                     args.clf_c, args.max_features, args.min_df, args.vec, args.target)
            cat = [" ".join(views[t][i] for t in TASKS) for i in range(len(common))]
            scores["concat"] = fit_view([cat[i] for i in tr], ytr, [cat[i] for i in va],
                                        args.clf_c, args.max_features, args.min_df, args.vec, args.target)

            arm_scores = {f"single_{t}": scores[t] for t in TASKS}
            arm_scores["concat"] = scores["concat"]
            arm_scores["ensemble"] = np.mean([scores[t] for t in TASKS], axis=0)

            for a, s in arm_scores.items():
                pooled[a]["y"].extend(yva.tolist())
                pooled[a]["s"].extend(np.asarray(s).tolist())
                if args.target == "moca" or len(np.unique(yva)) > 1:
                    fold_scores[a].append(met(yva, s))

    table = {}
    for a, d in pooled.items():
        if not d["y"]:
            continue
        yy = np.array(d["y"])
        ss = np.array(d["s"])
        table[a] = met(yy, ss)

    print(f"\n=== P3 四任务聚合 / {args.target} / {args.folds}折×{args.repeats}重复 ===")
    keys = (["mae", "rmse", "spearman"] if args.target == "moca"
            else ["accuracy", "mcc", "auc"])
    for a in arms:
        if a in table:
            print(f"{a:16s} " + "  ".join(f"{k}={table[a][k]:.3f}" for k in keys))

    print("\n=== 逐折配对（vs single_tjuad_2_1）===")
    base = fold_scores["single_tjuad_2_1"]
    paired = {}
    for a in arms:
        if a == "single_tjuad_2_1" or not fold_scores[a]:
            continue
        n = min(len(base), len(fold_scores[a]))
        row = {}
        for k in keys:
            x = np.array([m[k] for m in fold_scores[a][:n]], float)
            b = np.array([m[k] for m in base[:n]], float)
            d = x - b
            p = 1.0
            if np.any(d != 0):
                try:
                    p = float(wilcoxon(d).pvalue)
                except ValueError:
                    p = 1.0
            row[k] = {"delta": float(np.mean(d)), "p": p, "n": n}
            star = "*" if p < .05 else ""
            print(f"  {a:16s} Δ{k:9s} {np.mean(d):+.3f} p={p:.4f}{star}")
        paired[a] = row

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"target": args.target, "n": len(common), "tasks": TASKS,
             "folds": args.folds, "repeats": args.repeats,
             "table": table, "paired_vs_tjuad_2_1": paired},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="binary", choices=["binary", "label", "moca"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vec", default="char", choices=["char", "word"])
    ap.add_argument("--clf-c", type=float, default=1.0)
    ap.add_argument("--max-features", type=int, default=50000)
    ap.add_argument("--min_df", type=int, default=2)
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
