"""B1 · H3 配对反事实训练（RankSVM 方向 + 阈值分类）。

和以前所有"把合成样本加进训练集"的臂不同：这里只从**同一说话人、同一张图、
只改认知状态**的最小对立对里学一个"严重度方向"，再把这个方向用到真实数据上。

- 正样本对：同一 source 的两个版本，MoCA 更低（更受损）的那个文本减另一个；
- 反样本对：反向相减；
- 线性 RankSVM（LinearSVC on difference vectors）学 w，s(x)=w·x 即严重度方向；
- 阈值在**训练折的真实样本**上按 balanced accuracy 选，验证折不参与。

对照臂：`none` = 只用真实训练集的 LinearSVC（与 ablate_cv 同一实现）。
报告 pooled 指标 + 逐折配对 Wilcoxon（25 折，5 折×5 重复）。

用法：
    python -m scripts.pairwise_counterfactual --dataset tjuad_2_1 \
        --synth outputs/exp1/filtered_tjuad_2_1_atom_j.jsonl \
        --pair-source synth --out outputs/exp1/cv_pair_counterfactual.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.io import read_jsonl
from src.common.metrics import bin_metrics
from src.exp1_text_aug.evaluate import _y, fit_predict, make_vec


def load_synth(path):
    rows = [r for r in read_jsonl(path) if (r.get("transcript") or "").strip()]
    out = []
    for r in rows:
        m = r.get("target_moca")
        if m is None:
            continue
        out.append({"source_id": r.get("source_id"), "speaker": r.get("speaker"),
                    "text": r["transcript"], "moca": float(m),
                    "mode": r.get("mode")})
    return out


def build_pairs(real_by_id, synth_by_src, train_spk, pair_source):
    """返回 [(more_impaired_text, less_impaired_text), ...]，同一 source 内配对。"""
    pairs = []
    for src, variants in synth_by_src.items():
        # 只允许训练折说话人的 source 进配对，否则等于把验证折内容泄漏进训练
        if variants and (variants[0].get("speaker") not in train_spk):
            continue
        base = real_by_id.get(src)

        def add(ta, ma, tb, mb):
            if abs(ma - mb) < 1e-6:
                return
            # MoCA 越低越受损：更受损的放前面
            pairs.append((ta, tb) if ma < mb else (tb, ta))

        # synth–synth：同一 source 的两个合成版本（风格最匹配）
        if pair_source in ("all", "synth"):
            for i in range(len(variants)):
                for j in range(i + 1, len(variants)):
                    add(variants[i]["text"], variants[i]["moca"],
                        variants[j]["text"], variants[j]["moca"])
        # real–synth：真实母本 vs 合成版本（有真实锚点）
        if pair_source in ("all", "real") and base is not None and base.get("moca") is not None:
            for v in variants:
                add(base["transcript"], float(base["moca"]), v["text"], v["moca"])
    return pairs


def balanced_acc(y, pred):
    vals = []
    for c in (0, 1):
        m = y == c
        if m.any():
            vals.append(float((pred[m] == c).mean()))
    return float(np.mean(vals)) if vals else 0.0


def best_threshold(scores, y):
    """在训练折真实样本上选使 balanced accuracy 最大的阈值。"""
    cand = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, 91)))
    best_t, best_v = float(np.median(scores)), -1.0
    for t in cand:
        v = balanced_acc(y, (scores > t).astype(int))
        if v > best_v:
            best_v, best_t = v, float(t)
    return best_t


def run_pair_arm(Xtr_txt, ytr, Xva_txt, yva, pairs, C, max_features, min_df, vec):
    """pairs: [(more_txt, less_txt)]；返回 (pred, score, n_pairs)。"""
    from sklearn.svm import LinearSVC

    if not pairs:
        return None, None, 0
    # 词表只在训练折（真实 train + 配对文本）上拟合，验证折不参与
    all_text = list(Xtr_txt) + [t for p in pairs for t in p]
    vz = make_vec(max_features=max_features, min_df=min_df, vec=vec)
    vz.fit(all_text)
    Xtr = vz.transform(Xtr_txt)
    Xva = vz.transform(Xva_txt)
    Xm = vz.transform([p[0] for p in pairs])
    Xl = vz.transform([p[1] for p in pairs])
    from scipy.sparse import vstack as sp_vstack
    D = sp_vstack([(Xm - Xl), -(Xm - Xl)]).tocsr()
    yy = np.array([1] * len(pairs) + [-1] * len(pairs))
    clf = LinearSVC(C=C, dual=True, max_iter=8000).fit(D, yy)
    s_tr = clf.decision_function(Xtr)
    s_va = clf.decision_function(Xva)
    t = best_threshold(s_tr, ytr)
    return (s_va > t).astype(int), s_va, len(pairs)


def main(args):
    from src.data.dataset import load_records
    from sklearn.model_selection import StratifiedGroupKFold
    from scipy.stats import wilcoxon

    recs = [r for r in load_records(args.dataset) if (r.get("transcript") or "").strip()]
    for r in recs:
        r.setdefault("label_bin", 0 if int(r.get("label", 0)) == 0 else 1)
    y = np.array([_y(r, args.target) for r in recs])
    groups = [r.get("speaker") or r["sample_id"] for r in recs]
    real_by_id = {r["sample_id"]: r for r in recs}

    synth = load_synth(args.synth)
    synth_by_src = defaultdict(list)
    for s in synth:
        synth_by_src[s["source_id"]].append(s)
    print(f"[data] n={len(recs)} speakers={len(set(groups))}  synth={len(synth)} "
          f"sources={len(synth_by_src)} pair_source={args.pair_source}")

    clf_kw = dict(C=args.clf_c, max_features=args.max_features,
                  min_df=args.min_df, vec=args.vec)

    pooled = {"none": [], "pair": []}
    folds = {"none": [], "pair": []}
    for rep in range(args.repeats):
        skf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True,
                                   random_state=args.seed + rep)
        acc = {a: {"y": [], "p": [], "s": []} for a in ("none", "pair")}
        for tr_idx, va_idx in skf.split(recs, y, groups):
            tr = [recs[i] for i in tr_idx]
            va = [recs[i] for i in va_idx]
            ytr = np.array([_y(r, args.target) for r in tr])
            yva = np.array([_y(r, args.target) for r in va])
            tr_spk = {r.get("speaker") or r["sample_id"] for r in tr}

            # ---- none
            pred, prob, _ = fit_predict(tr, va, args.target, seed=args.seed, **clf_kw)
            acc["none"]["y"].extend(yva.tolist())
            acc["none"]["p"].extend(np.asarray(pred).tolist())
            acc["none"]["s"].extend(np.asarray(prob if prob is not None else pred).tolist())

            # ---- pair
            pairs = build_pairs(real_by_id, synth_by_src, tr_spk, args.pair_source)
            pred_p, s_va, n_pairs = run_pair_arm(
                [r["transcript"] for r in tr], ytr,
                [r["transcript"] for r in va], yva, pairs,
                args.clf_c, args.max_features, args.min_df, args.vec)
            if pred_p is None:
                continue
            acc["pair"]["y"].extend(yva.tolist())
            acc["pair"]["p"].extend(np.asarray(pred_p).tolist())
            acc["pair"]["s"].extend(np.asarray(s_va).tolist())
            if len(np.unique(yva)) > 1:
                folds["none"].append(bin_metrics(yva, pred, prob))
                folds["pair"].append(bin_metrics(yva, pred_p, s_va))

        for a in ("none", "pair"):
            d = acc[a]
            if not d["y"]:
                continue
            pr = np.array(d["s"]) if len(d["s"]) == len(d["y"]) else None
            pooled[a].append(bin_metrics(np.array(d["y"]), np.array(d["p"]), pr))

    table = {}
    for a, ms in pooled.items():
        if ms:
            table[a] = {k: (float(np.mean([m[k] for m in ms])),
                            float(np.std([m[k] for m in ms]))) for k in ms[0]}

    keys = ["accuracy", "mcc", "auc"]
    n = min(len(folds["none"]), len(folds["pair"]))
    print(f"\n=== {args.dataset} / {args.target} / pair-source={args.pair_source} "
          f"/ {args.folds}折×{args.repeats}重复 ===")
    for a in ("none", "pair"):
        if a in table:
            print(f"{a:6s} " + "  ".join(
                f"{k}={table[a][k][0]:.3f}±{table[a][k][1]:.3f}" for k in keys))

    print(f"\n=== 逐折配对差（pair − none，n={n} 折）===")
    sig = {}
    for k in keys:
        a = np.array([m[k] for m in folds["pair"][:n]], float)
        b = np.array([m[k] for m in folds["none"][:n]], float)
        d = a - b
        p = 1.0
        if np.any(d != 0):
            try:
                p = float(wilcoxon(d).pvalue)
            except ValueError:
                p = 1.0
        sig[k] = {"delta": float(np.mean(d)), "p": p, "n": n}
        star = "*" if p < 0.05 else ""
        print(f"  Δ{k:9s} {np.mean(d):+.3f}  p={p:.4f}{star}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"dataset": args.dataset, "target": args.target,
             "pair_source": args.pair_source, "synth": args.synth,
             "folds": args.folds, "repeats": args.repeats,
             "n": len(recs), "table": table, "paired": sig},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--synth", required=True)
    ap.add_argument("--target", default="binary", choices=["binary", "label"])
    ap.add_argument("--pair-source", choices=["synth", "real", "all"], default="synth",
                    help="配对从哪来：synth=只配合同一 source 的合成版本（风格最匹配）")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vec", default="char", choices=["char", "word"])
    ap.add_argument("--clf-c", type=float, default=1.0)
    ap.add_argument("--max-features", type=int, default=50000)
    ap.add_argument("--min_df", type=int, default=2)
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
