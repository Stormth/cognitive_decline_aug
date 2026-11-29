"""Exp1 评估：增广倍数扫描 + 多种子 + RER/CI/McNemar 报告。

关键协议（备忘 8.3）：
- 倍数 1x/1.5x/2x/3x 在验证集上选，测试集只评一次
- 多种子 mean±std，不报单点
- RER 消除基线高低影响；McNemar 检验配对显著性
"""
import argparse
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer

from ..common.config import load_exp, load_paths
from ..common.io import read_jsonl, make_toy_records
from ..common.splits import subject_disjoint_split
from ..common.metrics import report_table, format_report
from ..data.dataset import build_splits


def train_eval(train, val, seed):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=8000)
    Xtr = vec.fit_transform([r["transcript"] for r in train])
    Xva = vec.transform([r["transcript"] for r in val])
    ytr = np.array([r["label"] for r in train])
    yva = np.array([r["label"] for r in val])
    clf = LinearSVC(C=1.0, random_state=seed, dual=True, max_iter=5000).fit(Xtr, ytr)
    pred = clf.predict(Xva)
    return yva, pred


def accuracy(y_true, pred):
    return float(np.mean(np.asarray(pred) == np.asarray(y_true)))


def main(args):
    cfg = load_exp("exp1_text_aug")
    paths = load_paths()
    ec = cfg["eval"]

    if args.dry_run:
        base_records = make_toy_records(n=60, seed=42)
        # 模拟增广：复制训练样本并轻度扰动文本
        aug_records = []
        for r in base_records:
            aug_records.append({**r, "sample_id": r["sample_id"] + "_aug",
                                "transcript": r["transcript"] + " um"})
        parts = {"train": base_records, "val": make_toy_records(n=20, seed=7)}
    else:
        parts = build_splits({"dataset": cfg["dataset"],
                              "split": {"seed": cfg["seed"], "val_frac": 0.2,
                                        "official_split": None},
                              "speaker_col": "speaker"}, dry_run=False)
        filt = read_jsonl(paths["out_root"] / "exp1" / "filtered_real.jsonl")
        parts["train"] = filt

    val = parts["val"]
    train_base = parts["train"]
    train_aug = [r for r in train_base if "source_id" in r] or train_base

    print("=== 增广倍数扫描（在 val 上选，跨 seed 报告 mean±std）===")
    for factor in ec["augment_factors"]:
        n_aug = int(len(train_aug) * max(0, factor - 1))
        subset = train_aug[:n_aug] if factor > 1 else []
        accs = []
        for seed in ec["seeds"]:
            yva, pb = train_eval(train_base, val, seed)
            _, pa = train_eval(train_base + subset, val, seed)
            accs.append((accuracy(yva, pb), accuracy(yva, pa)))
            if seed == ec["seeds"][0]:
                row = report_table(yva, pb, pa, n_boot=ec["bootstrap"], seed=seed)
        accs = np.array(accs)
        print(f"\n--- aug_factor={factor} ---")
        print(f"  acc: {accs[:,0].mean():.4f}±{accs[:,0].std():.4f} -> "
              f"{accs[:,1].mean():.4f}±{accs[:,1].std():.4f}")
        print(format_report(row, name=f"factor={factor}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_text_aug.yaml")
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
