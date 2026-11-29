"""Exp0 文本基线（线性版）：字符/词 n-gram TF-IDF + 线性模型。

为什么单独一支：
    BERT[CLS] 线性探针在 TJU-AD 图片描述上 AUC 只有 0.43（比瞎猜还差），
    而字符 TF-IDF + LinearSVC 在同一 split 上是 0.70。差别不在数据，在池化方式：
    短中文口语的 [CLS] 向量几乎不携带判别信息。
    所以"谁更强"要用同一把尺子量：本脚本给出可复现的线性基线，
    并且**只在 train 上 fit 词表**，避免泄漏。

三种目标共用同一套特征：
    label  : 0/1/2 三分类（正常/MCI/痴呆）
    binary : 0 vs ≥1（与 ADReSS 文献口径对齐）
    moca   : 连续回归（MAE 对比"永远预测均值"的基线）

运行：
    python -m src.exp0_baseline.train_text_linear --dataset tjuad_2_1 --target binary
    python -m src.exp0_baseline.train_text_linear --dataset adress --target label --analyzer word
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..common.config import load_paths
from ..common.io import read_jsonl
from ..common.metrics import bin_metrics, bootstrap_ci, reg_metrics


def load_split(dataset, target):
    """读 all.jsonl + official_split.jsonl；val 并进 train（样本少，val 只用于早停时再拆）。"""
    paths = load_paths()
    base = Path(paths["data_root"]) / "processed" / dataset
    recs = read_jsonl(base / "all.jsonl")
    off = base / "official_split.jsonl"
    split = {r["sample_id"]: r["split"] for r in read_jsonl(off)} if off.exists() else {}

    if target == "moca":
        recs = [r for r in recs if r.get("moca") is not None]
    y = np.array([float(r["moca"]) if target == "moca"
                  else (int(r.get("label_bin", 0 if r["label"] == 0 else 1)) if target == "binary"
                        else int(r["label"]))
                  for r in recs], dtype=float if target == "moca" else int)

    tr, te = [], []
    for i, r in enumerate(recs):
        s = split.get(r["sample_id"])
        (tr if s in ("train", "val") else te if s == "test" else tr).append(i)
    return recs, y, np.array(tr), np.array(te), bool(split)


def main(args):
    recs, y, tr, te, has_off = load_split(args.dataset, args.target)
    texts = [r.get(args.field) or r["transcript"] for r in recs]
    if not has_off:
        # 没有官方划分：退化为按 speaker 的一次 80/20 划分，仅用于自检
        from sklearn.model_selection import GroupShuffleSplit
        sp = np.array([r["speaker"] for r in recs])
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr, te = next(gss.split(np.zeros(len(sp)), groups=sp))
        print("[warn] 无官方划分，使用 seed=42 的 subject-disjoint 80/20")

    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer=args.analyzer, ngram_range=tuple(args.ngram),
                          min_df=args.min_df, max_features=args.max_features,
                          sublinear_tf=True)
    Xtr = vec.fit_transform([texts[i] for i in tr])
    Xte = vec.transform([texts[i] for i in te])
    print(f"[{args.dataset} | {args.target}] train={len(tr)} test={len(te)} "
          f"vocab={Xtr.shape[1]} ngram={tuple(args.ngram)}/{args.analyzer}")

    summary = {"dataset": args.dataset, "target": args.target,
               "feature": {"analyzer": args.analyzer, "ngram": list(args.ngram),
                           "min_df": args.min_df, "vocab": int(Xtr.shape[1])},
               "n_train": int(len(tr)), "n_test": int(len(te)),
               "split_mode": "official(val-merged-into-train)" if has_off else "seed42-80/20"}

    if args.target == "moca":
        from sklearn.linear_model import Ridge
        model = Ridge(alpha=args.alpha).fit(Xtr, y[tr])
        pred = model.predict(Xte)
        met = reg_metrics(y[te], pred)
        base_mae = float(np.mean(np.abs(y[te] - y[tr].mean())))
        summary.update({k: float(v) for k, v in met.items()})
        summary["mae_of_mean_baseline"] = base_mae
        for k, v in met.items():
            print(f"  {k:9s}: {v:.4f}")
        print(f"  均值基线 MAE: {base_mae:.4f}")
    else:
        from sklearn.svm import LinearSVC
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import Normalizer
        model = make_pipeline(Normalizer(), LinearSVC(C=args.C, dual=True,
                                                     max_iter=5000)).fit(Xtr, y[tr])
        pred = model.predict(Xte)
        prob = model.decision_function(Xte) if len(np.unique(y)) == 2 else None
        met = bin_metrics(y[te], pred, prob)
        summary.update({k: float(v) for k, v in met.items()})
        for k, v in met.items():
            print(f"  {k:9s}: {v:.4f}")
        _, lo, hi = bootstrap_ci(y[te], pred, "accuracy", 2000, 0.95, seed=42)
        summary["accuracy_ci"] = [lo, hi]
        print(f"  accuracy 95%CI: [{lo:.3f}, {hi:.3f}]")
        print(f"  测试集类别分布: {dict(zip(*np.unique(y[te].astype(int), return_counts=True)))}")
        # 混淆矩阵（三分类时看清是哪一类在拖后腿）
        if len(np.unique(y)) > 2:
            from sklearn.metrics import confusion_matrix
            print(f"  混淆矩阵(行=真值 0/1/2):\n{confusion_matrix(y[te], pred)}")

    if not args.no_save:
        out = Path(load_paths()["out_root"]) / "exp0" / f"text_linear_{args.dataset}_{args.target}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已写入 {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--target", default="binary", choices=["label", "binary", "moca"])
    ap.add_argument("--field", default="transcript")
    ap.add_argument("--analyzer", default="char_wb", choices=["char_wb", "char", "word"])
    ap.add_argument("--ngram", type=int, nargs=2, default=[1, 3])
    ap.add_argument("--min_df", type=int, default=2)
    ap.add_argument("--max_features", type=int, default=50000)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--no-save", action="store_true")
    main(ap.parse_args())
