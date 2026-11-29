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
from ..common.splits import assert_no_speaker_leak, resolve_official, subject_disjoint_indices
from ..common.metrics import bin_metrics, bootstrap_ci, reg_metrics
from ..common.feature_cache import cached_matrix, text_items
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
    if getattr(args, "text_model", None):
        feat_cfg["text_model"] = args.text_model
    if getattr(args, "max_length", None):
        feat_cfg["max_length"] = args.max_length
    dry = args.dry_run
    device = "cpu" if dry else feat_cfg["device"]
    if not dry:
        import torch
        device = "cuda" if torch.cuda.is_available() and device == "cuda" else "cpu"

    # 全量加载（真实数据只从集群 data_root 读）
    recs_all = load_records(cfg["dataset"], dry_run=dry)
    target = getattr(args, "target", None) or cfg.get("target", "label")
    # 特征在**全量**记录上算一次并缓存，再按 target 取子集：
    # 这样三类/二类/MoCA 三个实验共用同一份缓存，不会各算一遍。
    keep = [i for i, r in enumerate(recs_all)
            if target != "moca" or r.get("moca") is not None]
    recs = [recs_all[i] for i in keep]
    if target == "moca":
        y = np.array([float(r["moca"]) for r in recs])
    elif target == "binary":
        y = np.array([int(r.get("label_bin", 0 if r["label"] == 0 else 1)) for r in recs])
    else:
        y = np.array([r["label"] for r in recs])
    speakers = [r[cfg.get("speaker_col", "speaker")] for r in recs]
    print(f"全量样本={len(recs)}  device={device}")

    # 特征只提一次
    if dry:
        from sklearn.feature_extraction.text import HashingVectorizer
        vec = HashingVectorizer(n_features=256, alternate_sign=False)
        X = vec.transform([r["transcript"] for r in recs_all]).toarray()[keep]
    else:
        X_full = cached_matrix("text", cfg["dataset"], feat_cfg["text_model"],
                               text_items(recs_all, feat_cfg["max_length"]),
                               lambda: extract_text_features([r["transcript"] for r in recs_all],
                                                             feat_cfg["text_model"], device,
                                                             feat_cfg["max_length"],
                                                             feat_cfg["batch_size"]))
        X = X_full[keep]

    def save(summary):
        if dry:
            return
        paths = load_paths()
        default_ds = load_exp("exp0_baseline")["dataset"]
        tag = "" if target == "label" else f"_{target}"
        name = (f"text_baseline{tag}.json" if cfg["dataset"] == default_ds
                else f"text_baseline_{cfg['dataset']}{tag}.json")
        out = paths["out_root"] / "exp0" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"config": cfg["feature"], "dataset": cfg["dataset"],
                                   "target": target, "n_samples": len(recs),
                                   "metrics": summary},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已写入 {out}")

    # ---- 路线 0：MoCA 连续回归（Ridge，线性探针）----
    if target == "moca":
        from sklearn.linear_model import Ridge
        off = resolve_official(cfg, args.official_split, recs, dataset=cfg["dataset"])
        if off is not None:
            tr_idx, ev_idx, ev_name = off
        else:
            tr_idx, ev_idx = subject_disjoint_indices(speakers, cfg["split"].get("val_frac", 0.2), 42)
            ev_name = "val"
        model = Ridge(alpha=float(getattr(args, "alpha", None) or 1.0)).fit(X[tr_idx], y[tr_idx])
        pred = model.predict(X[ev_idx])
        m = reg_metrics(y[ev_idx], pred)
        print(f"[Exp0 MoCA | {ev_name}] train={len(tr_idx)} eval={len(ev_idx)} "
              f"y_mean={y[ev_idx].mean():.1f}")
        summary = {k: {"mean": float(v), "std": 0.0} for k, v in m.items()}
        for k, v in m.items():
            print(f"  {k:9s}: {v:.4f}")
        # 基线参照：永远预测训练集均值时的 MAE（衡量模型是否真的学到东西）
        base_mae = float(np.mean(np.abs(y[ev_idx] - y[tr_idx].mean())))
        summary["mae_of_mean_baseline"] = {"mean": base_mae, "std": 0.0}
        print(f"  均值基线 MAE: {base_mae:.4f}（模型必须显著低于它才算有效）")
        summary["_split"] = {"mode": "official" if off is not None else "seed-random",
                             "eval": ev_name, "n_train": len(tr_idx), "n_eval": len(ev_idx)}
        save(summary)
        return

    # ---- 路线 1：有官方划分 -> 固定 train/test，只评一次 ----
    off = resolve_official(cfg, args.official_split, recs, dataset=cfg["dataset"])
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
    ap.add_argument("--target", default=None,
                    help="label(默认)/binary(正常 vs 受损)/moca(连续回归)")
    ap.add_argument("--alpha", type=float, default=None, help="Ridge 正则强度（moca 目标）")
    ap.add_argument("--text-model", default=None, help="覆盖 configs 里的 text_model，如 bert-base-chinese")
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
