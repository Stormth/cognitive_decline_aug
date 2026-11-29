"""Exp0 文本基线：转录 -> 特征 -> 线性分类器。

复现协议（备忘 8.3）：
- 特征只提一次（昂贵），随后跨多个 seed 做 subject-disjoint 划分
- 每个 seed 报 accuracy/f1/mcc/auc，汇总 mean±std
- 汇总结果写 JSON 到 outputs/exp0/，供后续增广实验对照

运行：
    python -m src.exp0_baseline.train_text --dry-run
    python -m src.exp0_baseline.train_text --config configs/exp0_baseline.yaml
"""
import argparse
import json
import numpy as np

from ..common.config import load_exp, load_paths
from ..common.splits import assert_no_speaker_leak, subject_disjoint_indices
from ..common.metrics import bin_metrics, bootstrap_ci
from ..data.dataset import load_records


def extract_text_features(texts, model_name, device, max_length, batch_size):
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    feats = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", truncation=True,
                  padding=True, max_length=max_length).to(device)
        with torch.no_grad():
            out = model(**enc)
        feats.append(out.last_hidden_state[:, 0].cpu().numpy())
    return np.vstack(feats)


def build_clf(spec):
    from sklearn.svm import LinearSVC
    from sklearn.linear_model import LogisticRegression
    t = spec.get("type", "svm")
    # max_iter 默认 1000 在 768 维 BERT 特征上常不收敛（Liblinear 会报
    # ConvergenceWarning 且结果随 seed 抖动），这里固定到 5000。
    if t == "svm":
        return LinearSVC(C=spec.get("C", 1.0), dual=True, max_iter=5000)
    return LogisticRegression(C=spec.get("C", 1.0), max_iter=5000, dual=False)


def main(args):
    cfg = load_exp("exp0_baseline")
    if args.dataset:
        cfg["dataset"] = args.dataset
    feat_cfg = cfg["feature"]
    dry = args.dry_run
    device = "cpu" if dry else feat_cfg["device"]
    if not dry:
        import torch
        device = "cuda" if torch.cuda.is_available() and device == "cuda" else "cpu"

    # 全量加载（真实数据只从集群 data_root 读）
    recs = load_records(cfg["dataset"], dry_run=dry)
    y = np.array([r["label"] for r in recs])
    speakers = [r[cfg.get("speaker_col", "speaker")] for r in recs]
    print(f"全量样本={len(recs)}  device={device}")

    # 特征只提一次
    if dry:
        from sklearn.feature_extraction.text import HashingVectorizer
        vec = HashingVectorizer(n_features=256, alternate_sign=False)
        X = vec.transform([r["transcript"] for r in recs]).toarray()
    else:
        X = extract_text_features([r["transcript"] for r in recs],
                                  feat_cfg["text_model"], device,
                                  feat_cfg["max_length"], feat_cfg["batch_size"])

    seeds = cfg["eval"]["seeds"]
    val_frac = cfg["split"].get("val_frac", 0.2)
    all_metrics = {k: [] for k in ("accuracy", "f1", "mcc", "auc")}
    first_pred = None
    first_yval = None
    for seed in seeds:
        tr_idx, va_idx = subject_disjoint_indices(speakers, val_frac, seed)
        tr_sp = {speakers[i] for i in tr_idx}
        va_sp = {speakers[i] for i in va_idx}
        assert_no_speaker_leak([{"speaker": s} for s in tr_sp],
                               [{"speaker": s} for s in va_sp], "speaker")
        clf = build_clf(cfg["classifier"]).fit(X[tr_idx], y[tr_idx])
        pred = clf.predict(X[va_idx])
        prob = clf.decision_function(X[va_idx]) if hasattr(clf, "decision_function") else None
        m = bin_metrics(y[va_idx], pred, prob)
        for k in all_metrics:
            if k in m:
                all_metrics[k].append(m[k])
        if seed == seeds[0]:
            first_pred, first_yval = pred, y[va_idx]

    print("[Exp0 text baseline] mean±std over seeds", seeds)
    summary = {}
    for k, vals in all_metrics.items():
        if vals:
            arr = np.array(vals)
            summary[k] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}
            print(f"  {k:9s}: {arr.mean():.4f} ± {arr.std(ddof=0):.4f}")
    # 首个 seed 的 bootstrap CI（示例；正式报告可对每个 seed 给 CI）
    if first_pred is not None:
        _, lo, hi = bootstrap_ci(first_yval, first_pred, "accuracy",
                                 cfg["eval"]["bootstrap"], cfg["eval"]["ci"], seed=seeds[0])
        summary["accuracy_ci_seed0"] = [lo, hi]
        print(f"  accuracy 95%CI (seed={seeds[0]}): [{lo:.3f}, {hi:.3f}]")

    if not dry:
        paths = load_paths()
        out = paths["out_root"] / "exp0" / "text_baseline.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"config": cfg["feature"], "dataset": cfg["dataset"],
                                   "seeds": seeds, "n_samples": len(recs),
                                   "metrics": summary}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"结果已写入 {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp0_baseline.yaml")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
