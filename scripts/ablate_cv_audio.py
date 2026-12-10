"""声学增广的消融：重复分组 CV（与文本轨同一套协议，便于横向对比）。

协议（与 `scripts/ablate_cv.py` 一致，别放松）：
1. 按 speaker 分组切折；副本 `aug_of` 只允许进入母本说话人所在的训练折；
2. 倍数 = 训练集规模的倍数（1.5 = 加 50% 副本）；全报告，不只报最优；
3. `dup` 臂 = 折内把训练样本原样复制到同样条数，用于隔离"数据变多"；
4. 显著性用逐折配对 Wilcoxon（arm 与 none 共享同一折）。

特征：默认 61 维时序（C2 证明音频信号几乎全在这一族）；
      训练用 `small_sample.tuned_fit_predict`（内层 GroupKFold 选 scale/k/C）。

运行：
    python scripts/ablate_cv_audio.py --dataset adress --target binary \
        --aug outputs/exp2/aug_trim/augmented.jsonl --factors 1.0 1.5 2.0
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.feature_cache import audio_items, cached_matrix
from src.common.metrics import bin_metrics, reg_metrics
from src.common.small_sample import tuned_fit_predict
from src.data.acoustic_features import extract_temporal_features
from src.data.dataset import load_records
from src.common.io import read_jsonl


def _y(r, target):
    if target == "moca":
        return float(r["moca"])
    if target == "binary":
        return int(r.get("label_bin", 0 if int(r["label"]) == 0 else 1))
    return int(r["label"])


def feats(recs, ds, tag, vad="relative", kind="temporal"):
    """kind=temporal -> 61 维时序；kind=w2v -> 声学编码器均值+标准差（1536 维）。"""
    if kind == "w2v":
        from src.exp0_baseline.train_audio import extract_audio_features
        model = "microsoft/wavlm-base-plus"

        def compute_w2v():
            import torch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            return extract_audio_features([r["audio_path"] for r in recs], model, dev)

        return cached_matrix("audio", f"{ds}_{tag}", "wavlm_meanstd",
                             audio_items(recs), compute_w2v)

    def compute():
        return extract_temporal_features(recs, verbose=False, vad_mode=vad)
    # 缓存键里必须带 VAD 口径，否则换口径会读到旧特征
    return cached_matrix("audio", f"{ds}_{tag}_{vad}", "temporal61",
                         audio_items(recs), compute)


def sample_rows(rows, n, seed, target):
    """按类别分层抽 n 条副本（与文本轨同口径）。"""
    if n <= 0 or not rows:
        return []
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for r in rows:
        by[_y(r, target)].append(r)
    total = sum(len(v) for v in by.values())
    picked = []
    for cls, group in by.items():
        k = min(len(group), int(round(n * len(group) / total)))
        idx = rng.choice(len(group), size=k, replace=False)
        picked.extend(group[i] for i in idx)
    rng.shuffle(picked)
    return picked[:n]


def run_arm(recs, X, y, groups, aug_rows, Xaug, target, factors, folds, repeats,
            seed, dup=False):
    from sklearn.model_selection import StratifiedGroupKFold

    idx_of = {r["sample_id"]: i for i, r in enumerate(aug_rows)}
    by_spk = defaultdict(list)
    for r in aug_rows:
        by_spk[r.get("speaker") or r.get("aug_of")].append(r)

    pooled_rep = {f: [] for f in factors}
    per_fold = {f: [] for f in factors}

    for rep in range(repeats):
        skf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed + rep)
        acc = {f: {"y": [], "p": [], "prob": []} for f in factors}
        for tr_i, va_i in skf.split(X, y, groups):
            tr_spk = {groups[i] for i in tr_i}
            avail = [r for sp in tr_spk for r in by_spk.get(sp, [])]
            Xtr_r, ytr_r = X[tr_i], y[tr_i]
            gtr_r = np.array([groups[i] for i in tr_i])
            y_va = y[va_i]
            for f in factors:
                n_add = int(len(tr_i) * max(0.0, f - 1.0))
                if dup:
                    Xa = np.tile(Xtr_r, (n_add // max(len(tr_i), 1) + 1, 1))[:n_add]
                    ya = np.tile(ytr_r, (n_add // max(len(tr_i), 1) + 1))[:n_add]
                    ga = np.tile(gtr_r, (n_add // max(len(tr_i), 1) + 1))[:n_add]
                else:
                    if n_add <= 0:
                        chosen = []
                    elif n_add > len(avail):
                        continue                      # 池子不够，本折无定义
                    else:
                        chosen = sample_rows(avail, n_add, seed + 100 * rep, target)
                    ids = [idx_of[r["sample_id"]] for r in chosen]
                    Xa = Xaug[ids]
                    ya = np.array([_y(r, target) for r in chosen])
                    ga = np.array([r.get("speaker") or r.get("aug_of") for r in chosen])
                Xtr = np.vstack([Xtr_r, Xa]) if len(Xa) else Xtr_r
                ytr = np.concatenate([ytr_r, ya]) if len(Xa) else ytr_r
                gtr = np.concatenate([gtr_r, ga]) if len(Xa) else gtr_r
                pred, prob, _ = tuned_fit_predict(Xtr, ytr, X[va_i], gtr,
                                                  task=("reg" if target == "moca" else "clf"),
                                                  verbose=False)
                # _fit_one 返回 predict_proba 的 (n,2)，二元指标只要正类那一列
                if prob is not None and np.ndim(prob) == 2:
                    prob = np.asarray(prob)[:, 1]
                # _fit_one 返回 predict_proba 的 (n,2)，二元指标只要正类那一列
                if prob is not None and np.ndim(prob) == 2:
                    prob = np.asarray(prob)[:, 1]
                acc[f]["y"].extend(y_va.tolist())
                acc[f]["p"].extend(np.asarray(pred).tolist())
                if prob is not None:
                    acc[f]["prob"].extend(np.asarray(prob).tolist())
                if len(np.unique(y_va)) > 1:
                    per_fold[f].append(
                        reg_metrics(y_va, pred) if target == "moca"
                        else bin_metrics(y_va, pred, prob))
        for f in factors:
            d = acc[f]
            if not d["y"]:
                continue
            pr = np.array(d["prob"]) if len(d["prob"]) == len(d["y"]) else None
            pooled_rep[f].append(reg_metrics(np.array(d["y"]), np.array(d["p"]))
                                 if target == "moca"
                                 else bin_metrics(np.array(d["y"]), np.array(d["p"]), pr))
    pooled = {f: {k: (float(np.mean([m[k] for m in ms])), float(np.std([m[k] for m in ms])))
                  for k in ms[0]} for f, ms in pooled_rep.items() if ms}
    return pooled, per_fold


def paired(base, arm, keys):
    from scipy.stats import wilcoxon
    n = min(len(base), len(arm))
    out = {}
    for k in keys:
        a = np.array([m[k] for m in arm[:n]], float)
        b = np.array([m[k] for m in base[:n]], float)
        d = a - b
        if not np.any(np.isfinite(d)) or np.allclose(d, 0):
            out[k] = (0.0, 1.0, n)
            continue
        try:
            p = float(wilcoxon(d).pvalue)
        except ValueError:
            p = 1.0
        out[k] = (float(np.mean(d)), p, n)
    return out


def main(args):
    recs = [r for r in load_records(args.dataset) if r.get("audio_path")]
    if args.target == "moca":
        recs = [r for r in recs if r.get("moca") is not None]
    for r in recs:
        r.setdefault("label_bin", 0 if int(r.get("label", 0)) == 0 else 1)
    groups = [r.get("speaker") or r["sample_id"] for r in recs]
    y = np.array([_y(r, args.target) for r in recs])
    print(f"[data] {args.dataset} n={len(recs)} speakers={len(set(groups))} "
          f"pos_rate={y.mean():.3f}")

    X = feats(recs, args.dataset, "real", args.vad, args.feat)
    aug_rows, Xaug = [], np.zeros((0, X.shape[1]))
    if args.aug:
        aug_rows = [r for r in read_jsonl(args.aug) if r.get("audio_path")]
        # augmented.jsonl 里可能存的是相对仓库根的路径；从 worktree 运行时需解析
        from src.common.config import load_paths
        root = Path(load_paths()["project_root"])
        for r in aug_rows:
            ap = r["audio_path"]
            if not Path(ap).is_absolute():
                r["audio_path"] = str(root / ap)
        for r in aug_rows:
            r.setdefault("label_bin", 0 if int(r.get("label", 0)) == 0 else 1)
        Xaug = feats(aug_rows, Path(args.aug).parent.name, "aug", args.vad, args.feat)
        print(f"[aug] {len(aug_rows)} 条副本 <- {args.aug}")

    arms = [("none", False), ("dup", True)]
    if aug_rows:
        arms.append(("aug", False))

    table, folds_of = {}, {}
    for name, dup in arms:
        # none / dup 两臂绝不能吃到增广池（否则 "none@1.5" 其实就是 aug@1.5）
        pool_rows = aug_rows if name == "aug" else []
        pool_X = Xaug if name == "aug" else Xaug[:0]
        res, per_fold = run_arm(recs, X, y, groups, pool_rows, pool_X, args.target,
                                args.factors, args.folds, args.repeats, args.seed,
                                dup=dup)
        table[name] = res
        folds_of[name] = per_fold

    cols = ["accuracy", "mcc", "auc"] if args.target != "moca" else ["mae", "rmse", "spearman"]
    print(f"\n=== {args.dataset} / {args.target} / {args.folds}折×{args.repeats}重复 ===")
    print(f"{'arm':6} {'factor':>7} " + "  ".join(f"{c:>16}" for c in cols))
    for name, _ in arms:
        for f in args.factors:
            cell = table[name].get(f)
            if not cell:
                print(f"{name:6} {f:7.2f} " + "  ".join(f"{'—':>16}" for _ in cols))
                continue
            print(f"{name:6} {f:7.2f} " + "  ".join(
                f"{cell[c][0]:.3f}±{cell[c][1]:.3f}".rjust(16) for c in cols))

    base_folds = folds_of["none"].get(1.0, [])
    print(f"\n=== 配对差（vs none@1.0，逐折 Wilcoxon）===")
    for name, _ in arms:
        if name == "none":
            continue
        for f in args.factors:
            if f == 1.0 and name != "dup":
                continue
            armf = folds_of[name].get(f, [])
            if not base_folds or not armf:
                continue
            st = paired(base_folds, armf, [c for c in cols if c in base_folds[0]])
            cells = []
            for c in cols:
                if c not in st:
                    cells.append(f"{'—':>20}")
                    continue
                d, p, _ = st[c]
                cells.append(f"{d:+.3f} p={p:.3f}{'*' if p < 0.05 else ''}".rjust(20))
            print(f"{name:6} {f:7.2f} " + "  ".join(cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adress")
    ap.add_argument("--target", default="binary", choices=["label", "binary", "moca"])
    ap.add_argument("--aug", default=None, help="augmented.jsonl")
    ap.add_argument("--factors", type=float, nargs="+", default=[1.0, 1.5, 2.0])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vad", default="relative", choices=["relative", "floor", "absolute"])
    ap.add_argument("--feat", default="temporal", choices=["temporal", "w2v"],
                    help="temporal=61 维时序；w2v=WavLM 均值+标准差")
    main(ap.parse_args())
