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


def resolve_official(cfg, cli_path, recs):
    """解析官方划分。返回 (train_idx, eval_idx, eval_name) 或 None。

    `--official-split auto` 表示用 data_root/processed/<dataset>/official_split.jsonl。
    有官方划分时，seed 循环没有意义（划分固定），只评一次并给 bootstrap CI。
    """
    from pathlib import Path
    spec = cli_path or cfg["split"].get("official_split")
    if not spec:
        return None
    if str(spec).lower() == "auto":
        spec = load_paths()["data_root"] / "processed" / cfg["dataset"] / "official_split.jsonl"
    p = Path(spec)
    if not p.exists():
        print(f"[warn] 官方划分文件不存在：{p}，退回按 seed 的 subject-disjoint 划分")
        return None
    from ..common.splits import apply_official_split, load_official_split
    parts = apply_official_split(recs, load_official_split(p))
    ids = {r["sample_id"]: i for i, r in enumerate(recs)}
    if not parts["train"]:
        return None
    ev_name = "test" if parts["test"] else "val"
    ev = parts["test"] or parts["val"]
    return ([ids[r["sample_id"]] for r in parts["train"]],
            [ids[r["sample_id"]] for r in ev], ev_name)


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

    def save(summary):
        if dry:
            return
        paths = load_paths()
        default_ds = load_exp("exp0_baseline")["dataset"]
        name = "text_baseline.json" if cfg["dataset"] == default_ds else f"text_baseline_{cfg['dataset']}.json"
        out = paths["out_root"] / "exp0" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"config": cfg["feature"], "dataset": cfg["dataset"],
                                   "n_samples": len(recs), "metrics": summary},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已写入 {out}")

    # ---- 路线 1：有官方划分 -> 固定 train/test，只评一次 ----
    off = resolve_official(cfg, args.official_split, recs)
    if off is not None:
        tr_idx, ev_idx, ev_name = off
        clf = build_clf(cfg["classifier"]).fit(X[tr_idx], y[tr_idx])
        pred = clf.predict(X[ev_idx])
        prob = clf.decision_function(X[ev_idx]) if hasattr(clf, "decision_function") else None
        m = bin_metrics(y[ev_idx], pred, prob)
        print(f"[Exp0 text | 官方划分] train={len(tr_idx)} {ev_name}={len(ev_idx)} "
              f"类别={sorted(set(y.tolist()))}")
        summary = {}
        for k, v in m.items():
            summary[k] = {"mean": float(v), "std": 0.0}
            print(f"  {k:9s}: {v:.4f}")
        _, lo, hi = bootstrap_ci(y[ev_idx], pred, "accuracy",
                                 cfg["eval"]["bootstrap"], cfg["eval"]["ci"], seed=42)
        summary["accuracy_ci"] = [lo, hi]
        summary["_split"] = {"mode": "official", "eval": ev_name,
                             "n_train": len(tr_idx), "n_eval": len(ev_idx)}
        print(f"  accuracy 95%CI: [{lo:.3f}, {hi:.3f}]")
        save(summary)
        return

    # ---- 路线 2：无官方划分 -> 跨 seed 的 subject-disjoint 随机划分 ----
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

    summary["_split"] = {"mode": "seed-random", "seeds": seeds, "val_frac": val_frac}
    save(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp0_baseline.yaml")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--official-split", default=None,
                    help="官方划分 jsonl 路径；传 auto 用 data_root/processed/<dataset>/official_split.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
