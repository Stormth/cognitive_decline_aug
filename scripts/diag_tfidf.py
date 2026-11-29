"""诊断：ASR 转录里到底有没有信号？（字符 TF-IDF + 线性模型）

为什么需要这个诊断：
    BERT[CLS] + LinearSVC 在 TJU-AD 图片描述上跑出 AUC 0.43 / MoCA MAE 4.10
    （比"永远预测均值"的 3.08 还差）。这有两种可能：
      (a) 特征太弱（[CLS] 池化对短中文口语不敏感）
      (b) 数据本身没信号（ASR 抹掉了不流畅/韵律，剩下的词表信息不足以判认知）
    两者对应完全不同的下一步：换特征 vs 换模态（上音频）。

做法：
    字符 n-gram TF-IDF 是文本分类的强基线，且不需要 GPU。
    **只在 train 上 fit**，test 只 transform，避免词表泄漏。
    同时给"长度基线"（用字数当唯一特征），用来判断模型是不是只在学"说得长短"。

运行（集群）：
    python -m scripts.diag_tfidf --dataset tjuad_2_1 --field transcript
    python -m scripts.diag_tfidf --dataset tjuad_2_1 --target label --ngram 1 3
"""
import argparse
import json
import sys

import numpy as np

from src.common.config import load_paths
from src.common.io import read_jsonl
from src.common.metrics import bin_metrics, reg_metrics


def load(dataset, target):
    paths = load_paths()
    base = paths["data_root"] / "processed" / dataset
    recs = read_jsonl(base / "all.jsonl")
    split = {r["sample_id"]: r["split"] for r in read_jsonl(base / "official_split.jsonl")}
    if target == "moca":
        recs = [r for r in recs if r.get("moca") is not None]
    y = np.array([float(r["moca"]) if target == "moca"
                  else (int(r["label_bin"]) if target == "binary" else int(r["label"]))
                  for r in recs])
    idx = {"train": [], "test": []}
    for i, r in enumerate(recs):
        s = split.get(r["sample_id"])
        if s == "val":          # 官方 val 并进 train（调参用不上时，样本更值钱）
            idx["train"].append(i)
        elif s in idx:
            idx[s].append(i)
    return recs, y, idx


def main(args):
    recs, y, idx = load(args.dataset, args.target)
    tr, te = np.array(idx["train"]), np.array(idx["test"])
    texts = [r.get(args.field) or r["transcript"] for r in recs]
    print(f"{args.dataset} target={args.target} train={len(tr)} test={len(te)} "
          f"类分布={dict(zip(*np.unique(y[te], return_counts=True)))}")

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer

    def run(Xtr, Xte, tag):
        if args.target == "moca":
            from sklearn.linear_model import Ridge
            m = Ridge(alpha=args.alpha).fit(Xtr, y[tr])
            p = m.predict(Xte)
            met = reg_metrics(y[te], p)
            # 均值基线
            base = float(np.mean(np.abs(y[te] - y[tr].mean())))
            print(f"  [{tag}] MAE={met['mae']:.3f} (均值基线 {base:.3f})  "
                  f"rho={met['spearman']:.3f}  r={met['pearson']:.3f}")
        else:
            from sklearn.svm import LinearSVC
            m = make_pipeline(Normalizer(), LinearSVC(C=args.C, dual=True, max_iter=5000)).fit(Xtr, y[tr])
            pred = m.predict(Xte)
            prob = m.decision_function(Xte) if y[tr].ndim == 1 and len(np.unique(y)) == 2 else None
            met = bin_metrics(y[te], pred, prob)
            print(f"  [{tag}] " + "  ".join(f"{k}={v:.3f}" for k, v in met.items()))

    # 1) 字符 n-gram（主诊断）
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(args.ngram[0], args.ngram[1]),
                          min_df=args.min_df, max_features=args.max_features,
                          sublinear_tf=True)
    Xtr = vec.fit_transform([texts[i] for i in tr])
    Xte = vec.transform([texts[i] for i in te])
    print(f"  词表={Xtr.shape[1]} 非零特征/样本={Xtr.nnz / max(len(tr), 1):.0f}")
    run(Xtr, Xte, f"char{args.ngram[0]}-{args.ngram[1]} tfidf")

    # 2) 长度单特征：如果它就能达到同样效果，说明模型只学到"说得多/少"
    Ltr = np.array([[len(texts[i])] for i in tr], dtype=float)
    Lte = np.array([[len(texts[i])] for i in te], dtype=float)
    mu, sd = Ltr.mean(), Ltr.std() or 1.0
    run((Ltr - mu) / sd, (Lte - mu) / sd, "只用字数")

    if args.field != "text":
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--target", default="label", choices=["label", "binary", "moca"])
    ap.add_argument("--field", default="transcript")
    ap.add_argument("--ngram", type=int, nargs=2, default=[1, 3])
    ap.add_argument("--min_df", type=int, default=2)
    ap.add_argument("--max_features", type=int, default=50000)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    main(ap.parse_args())
