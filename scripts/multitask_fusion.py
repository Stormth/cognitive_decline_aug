"""P3 扩展 · 任务加权 + 声学融合（嵌套 CV stacking，防泄漏）。

外层 CV 的每个训练折内再做 5 折，得到各视图的 OOF 分数；
meta 学习器（logistic）只在 OOF 分数上训练，再作用于外层验证折。

比较四条臂：
- text_equal : 4 个文本视图 z-score 后等权平均（与 C44 的 ensemble 一致）
- text_stack : logistic 学习 4 个文本视图的权重
- audio_only : 61 维时序特征（task 2_1）单独分类
- fusion     : 4 个文本视图 + 声学分数一起 stacking

用法：
    python -m scripts.multitask_fusion --target binary \
        --out outputs/exp0/multitask_fusion_binary.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.common.metrics import bin_metrics  # noqa: E402
from src.exp1_text_aug.evaluate import make_vec, _y  # noqa: E402
from multitask_aggregate import load_views, TASKS  # noqa: E402


def zfit(s_tr, s_va):
    mu, sd = float(np.mean(s_tr)), float(np.std(s_tr) + 1e-9)
    return (s_tr - mu) / sd, (s_va - mu) / sd


def fit_text(texts_tr, ytr, texts_va, C, max_features, min_df, vec):
    from sklearn.svm import LinearSVC
    vz = make_vec(max_features=max_features, min_df=min_df, vec=vec)
    Xtr = vz.fit_transform(texts_tr)
    Xva = vz.transform(texts_va)
    clf = LinearSVC(C=C, dual=True, max_iter=8000).fit(Xtr, ytr)
    return clf.decision_function(Xtr), clf.decision_function(Xva)


def fit_audio(Xtr, ytr, Xva, C=0.1):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C, class_weight="balanced", max_iter=3000),
    )
    model.fit(Xtr, ytr)
    return model.decision_function(Xtr), model.decision_function(Xva)


def load_audio(view_task):
    """对齐到 common speakers 的 task 2_1 时序特征。"""
    from src.common.feature_cache import audio_items, cached_matrix
    from src.data.acoustic_features import extract_temporal_features
    from src.data.dataset import load_records

    recs = load_records(view_task)
    X = cached_matrix("acoustic", view_task, "temporal_v1|relative|8",
                      audio_items(recs),
                      lambda: extract_temporal_features(recs))
    idx = {r["sample_id"]: i for i, r in enumerate(recs)}
    return {r["sample_id"]: X[idx[r["sample_id"]]] for r in recs}


def main(args):
    from sklearn.model_selection import KFold, StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from scipy.stats import wilcoxon

    common, views, metas = load_views()
    y = np.array([_y(m, args.target) for m in metas])
    n = len(common)
    print(f"[data] common={n} pos_rate={y.mean():.3f}")

    audio_map = load_audio("tjuad_2_1")
    # 按 common 顺序取音频特征（用 2_1 的 sample_id）
    from src.data.dataset import load_records
    rec2 = {r["speaker"]: r for r in load_records("tjuad_2_1")}
    Xa = np.vstack([audio_map[rec2[k]["sample_id"]] for k in common])
    print(f"[audio] X={Xa.shape}")

    arms = ["text_equal", "text_stack", "audio_only", "fusion"]
    pooled = {a: {"y": [], "s": []} for a in arms}
    fold_scores = {a: [] for a in arms}

    def met(yv, ss):
        return bin_metrics(yv, (ss > 0).astype(int), ss)

    for rep in range(args.repeats):
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + rep)
        for tr, va in skf.split(np.zeros(n), y):
            ytr, yva = y[tr], y[va]
            # ---------- inner OOF scores on outer-train ----------
            inner = StratifiedKFold(n_splits=args.inner_folds, shuffle=True,
                                    random_state=args.seed + 1000 + rep)
            Soof = np.zeros((len(tr), len(TASKS) + 1))
            for itr, iva in inner.split(np.zeros(len(tr)), ytr):
                gtr, gva = tr[itr], tr[iva]
                for j, t in enumerate(TASKS):
                    tx = views[t]
                    s_tr, s_va = fit_text([tx[i] for i in gtr], ytr[itr],
                                          [tx[i] for i in gva],
                                          args.clf_c, args.max_features, args.min_df, args.vec)
                    Soof[iva, j] = zfit(s_tr, s_va)[1]
                s_tr, s_va = fit_audio(Xa[gtr], ytr[itr], Xa[gva], args.audio_c)
                Soof[iva, -1] = zfit(s_tr, s_va)[1]

            # meta 学习器只在 OOF 上训练
            meta_text = LogisticRegression(C=0.5, max_iter=2000).fit(Soof[:, :4], ytr)
            meta_fuse = LogisticRegression(C=0.5, max_iter=2000).fit(Soof, ytr)

            # ---------- outer-val scores（在外层 train 上重训） ----------
            Sva = np.zeros((len(va), len(TASKS) + 1))
            for j, t in enumerate(TASKS):
                tx = views[t]
                s_tr, s_va = fit_text([tx[i] for i in tr], ytr, [tx[i] for i in va],
                                      args.clf_c, args.max_features, args.min_df, args.vec)
                Sva[:, j] = zfit(s_tr, s_va)[1]
            s_tr, s_va = fit_audio(Xa[tr], ytr, Xa[va], args.audio_c)
            Sva[:, -1] = zfit(s_tr, s_va)[1]

            arm_scores = {
                "text_equal": Sva[:, :4].mean(axis=1),
                "text_stack": meta_text.decision_function(Sva[:, :4]),
                "audio_only": Sva[:, -1],
                "fusion": meta_fuse.decision_function(Sva),
            }
            for a, s in arm_scores.items():
                pooled[a]["y"].extend(yva.tolist())
                pooled[a]["s"].extend(np.asarray(s).tolist())
                fold_scores[a].append(met(yva, s))

    table = {a: met(np.array(d["y"]), np.array(d["s"]))
             for a, d in pooled.items() if d["y"]}

    print(f"\n=== P3 扩展 / {args.target} / {args.folds}×{args.repeats} ===")
    for a in arms:
        if a in table:
            print(f"{a:12s} acc={table[a]['accuracy']:.3f} mcc={table[a]['mcc']:.3f} "
                  f"auc={table[a]['auc']:.3f}")

    print("\n=== 逐折配对（vs text_equal）===")
    base = fold_scores["text_equal"]
    paired = {}
    for a in arms:
        if a == "text_equal":
            continue
        nf = min(len(base), len(fold_scores[a]))
        row = {}
        for k in ("accuracy", "mcc", "auc"):
            x = np.array([m[k] for m in fold_scores[a][:nf]], float)
            b = np.array([m[k] for m in base[:nf]], float)
            d = x - b
            p = 1.0
            if np.any(d != 0):
                try:
                    p = float(wilcoxon(d).pvalue)
                except ValueError:
                    p = 1.0
            row[k] = {"delta": float(np.mean(d)), "p": p, "n": nf}
            star = "*" if p < .05 else ""
            print(f"  {a:12s} Δ{k:9s} {np.mean(d):+.3f} p={p:.4f}{star}")
        paired[a] = row

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"target": args.target, "n": n, "tasks": TASKS,
             "folds": args.folds, "repeats": args.repeats,
             "inner_folds": args.inner_folds,
             "table": table, "paired_vs_text_equal": paired},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="binary", choices=["binary"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vec", default="char", choices=["char", "word"])
    ap.add_argument("--clf-c", type=float, default=1.0)
    ap.add_argument("--audio-c", type=float, default=0.1)
    ap.add_argument("--max-features", type=int, default=50000)
    ap.add_argument("--min_df", type=int, default=2)
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
