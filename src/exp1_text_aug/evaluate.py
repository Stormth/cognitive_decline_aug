"""Exp1 评估：增广倍数扫描（val 选倍数，test 只评一次）+ RER / CI / McNemar。

协议（备忘 8.3，不能松）：
1. 只在 **train** 上训练，**val** 上选倍数，**test** 上只评一次；
2. 官方划分给的是 train/test，没有 val → 从官方 train 里按 **speaker** 再切 20% 作 val，
   保证 val 的说话人不会出现在训练集里；
3. 合成样本按 `source_id` 与真实样本同源，只能加进训练集，绝不能进 val/test；
4. 报告多种子 mean±std（种子只影响合成子集抽样与 bootstrap，不影响划分）。

运行：
    python -m src.exp1_text_aug.evaluate --dataset tjuad_2_1 --target binary
    python -m src.exp1_text_aug.evaluate --target moca --factors 1.0 1.5 2.0 3.0
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..common.config import load_exp, load_paths
from ..common.io import read_jsonl, make_toy_records
from ..common.metrics import bin_metrics, reg_metrics, report_table, format_report, rer
from ..common.splits import resolve_official, subject_disjoint_split


# ------------------------------------------------------------------ 数据
def _y(rec, target):
    if target == "moca":
        return float(rec["moca"])
    if target == "binary":
        return int(rec.get("label_bin", 0 if int(rec["label"]) == 0 else 1))
    return int(rec["label"])


def load_parts(ds, target, seed=42, dry_run=False):
    """返回 (train, val, test)。test 可能为 None（无官方划分时）。"""
    if dry_run:
        recs = make_toy_records(n=80, seed=seed)
        for r in recs:
            r.setdefault("moca", 26.0 - 8 * r["label"])
        tr, va = subject_disjoint_split(recs, val_frac=0.25, seed=seed)
        return tr, va, None

    recs = load_records_safe(ds)
    if target == "moca":
        recs = [r for r in recs if r.get("moca") is not None]
    paths = load_paths()
    off = resolve_official({"split": {"official_split": "auto"}},
                           "auto", recs, dataset=ds, data_root=paths["data_root"])
    if off:
        tr_idx, te_idx, name = off
        official_train = [recs[i] for i in tr_idx]
        test = [recs[i] for i in te_idx]
        train, val = subject_disjoint_split(official_train, val_frac=0.2, seed=seed)
        print(f"[split] 官方 {name}: {len(test)}；官方 train {len(official_train)} "
              f"→ train {len(train)} / val {len(val)}（按 speaker 切）")
        return train, val, test
    tr, va = subject_disjoint_split(recs, val_frac=0.2, seed=seed)
    print(f"[split] 无官方划分，按 speaker 8/2 切：train {len(tr)} / val {len(va)}")
    return tr, va, None


def load_records_safe(ds):
    from ..data.dataset import load_records
    return load_records(ds)


# ------------------------------------------------------------------ 模型
VEC_SPECS = {
    # char_wb：本项目内部默认（中文没有词边界，字符 n-gram 更稳）
    "char": dict(analyzer="char_wb", ngram_range=(1, 3)),
    # word：与 Hlédiková 2022 等英文艺文对齐的探针（论文用 word n-gram + SVM）
    "word": dict(analyzer="word", ngram_range=(1, 2), lowercase=True),
}


def make_vec(max_features=50000, min_df=2, vec="char"):
    from sklearn.feature_extraction.text import TfidfVectorizer
    spec = VEC_SPECS.get(vec, VEC_SPECS["char"])
    return TfidfVectorizer(min_df=min_df, max_features=max_features,
                           sublinear_tf=True, **spec)


def fit_predict(train, val_or_test, target, seed=42, C=1.0, max_features=50000,
                min_df=2, vec="char"):
    """返回 (pred, prob, 词表大小)。分类用 LinearSVC，回归用 Ridge。

    C / max_features / min_df 可调：用来检验"增广是否有害取决于模型容量"
    （README C22）——如果强正则下增广不再有害，说明问题在探针而非增广。
    """
    from sklearn.svm import LinearSVC
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer

    texts_tr = [r["transcript"] for r in train]
    texts_te = [r["transcript"] for r in val_or_test]
    ytr = np.array([_y(r, target) for r in train])
    vectorizer = make_vec(max_features=max_features, min_df=min_df, vec=vec)
    Xtr = vectorizer.fit_transform(texts_tr)
    Xte = vectorizer.transform(texts_te)

    if target == "moca":
        model = Ridge(alpha=1.0).fit(Xtr, ytr)
        return model.predict(Xte), None, Xtr.shape[1]

    ytr = ytr.astype(int)
    clf = make_pipeline(Normalizer(), LinearSVC(C=C, dual=True, max_iter=5000,
                                               random_state=seed)).fit(Xtr, ytr)
    pred = clf.predict(Xte)
    n_cls = len(np.unique(ytr))
    prob = clf.decision_function(Xte) if n_cls == 2 else None
    return pred, prob, Xtr.shape[1]


# ------------------------------------------------------------------ 抽样
def sample_synth(synth, n, seed, target):
    """按目标类别分层抽 n 条合成样本，避免抽样把类别分布带偏。"""
    if n <= 0 or not synth:
        return []
    rng = np.random.default_rng(seed)
    by_cls = {}
    for r in synth:
        by_cls.setdefault(_y(r, target), []).append(r)
    total = sum(len(v) for v in by_cls.values())
    picked = []
    for cls, rows in by_cls.items():
        k = min(len(rows), int(round(n * len(rows) / total)))
        idx = rng.choice(len(rows), size=k, replace=False)
        picked.extend(rows[i] for i in idx)
    # 不足则随机补齐，超了则裁掉
    rng.shuffle(picked)
    return picked[:n]


# ------------------------------------------------------------------ 主流程
def main(args):
    VEC = getattr(args, "vec", "char")
    cfg = load_exp("exp1_text_aug")
    paths = load_paths("local" if args.dry_run else None)
    ds = args.dataset or cfg["dataset"]
    target = args.target
    factors = args.factors or cfg["eval"]["augment_factors"]
    seeds = args.seeds or cfg["eval"]["seeds"]
    n_boot = args.bootstrap or cfg["eval"]["bootstrap"]

    if args.dry_run:
        train, val, test = load_parts(ds, target, seed=cfg["seed"], dry_run=True)
        synth = []
        for i, r in enumerate(train[:20]):
            synth.append({**r, "sample_id": f"toy_aug_{i}", "source_id": r["sample_id"],
                          "transcript": r["transcript"] + "嗯，那个。"})
    else:
        train, val, test = load_parts(ds, target, seed=cfg["seed"])
        synth_path = Path(args.synth) if args.synth else (
            paths["out_root"] / "exp1" / f"filtered_{ds}.jsonl")
        if not synth_path.exists():
            synth_path = paths["out_root"] / "exp1" / f"generated_{ds}_{cfg['generation'].get('target_scheme','moca')}.jsonl"
        synth = read_jsonl(synth_path) if synth_path.exists() else []
        if target == "moca":
            synth = [r for r in synth if r.get("target_moca") is not None or r.get("moca") is not None]
        # 合成样本的"真值"：用目标状态（不是原样本标签）
        for r in synth:
            if r.get("target_moca") is not None and "moca" not in r:
                r["moca"] = r["target_moca"]
        print(f"[synth] {len(synth)} 条来自 {synth_path.name}")

    y_val = np.array([_y(r, target) for r in val])
    y_test = np.array([_y(r, target) for r in test]) if test else None

    print(f"\n=== 基线（只用真实 train={len(train)}）===")
    pred_v0, prob_v0, vocab = fit_predict(train, val, target, seed=seeds[0], vec=VEC)
    base_val = (reg_metrics(y_val, pred_v0) if target == "moca"
                else bin_metrics(y_val, pred_v0, prob_v0))
    print("  val: " + ", ".join(f"{k}={v:.4f}" for k, v in base_val.items()))

    # ---- 倍数扫描（在 val 上）
    print(f"\n=== 倍数扫描（val 上选，{len(seeds)} 个种子）===")
    rows = []
    for f in factors:
        n_add = int(len(train) * max(0.0, f - 1.0))
        # 合成池不够就不要假装跑到该倍数：否则 2.0/3.0 会退化成同一个数，
        # 报告里看起来"平台期"，实际是没样本。
        if synth and n_add > len(synth):
            print(f"  factor={f:<4} 跳过：需要 {n_add} 条，合成池只有 {len(synth)} 条")
            continue
        scores = []
        for s in seeds:
            add = sample_synth(synth, n_add, s, target) if n_add > 0 else []
            pred, prob, _ = fit_predict(train + add, val, target, seed=s, vec=VEC)
            met = (reg_metrics(y_val, pred) if target == "moca"
                   else bin_metrics(y_val, pred, prob))
            scores.append(met)
        agg = {k: (float(np.mean([m[k] for m in scores])),
                   float(np.std([m[k] for m in scores]))) for k in scores[0]}
        key = "mae" if target == "moca" else "accuracy"
        rows.append({"factor": f, "n_add": n_add, "metrics": agg})
        line = "  ".join(f"{k}={v[0]:.4f}±{v[1]:.4f}" for k, v in agg.items())
        print(f"  factor={f:<4} (+{n_add:>4} 条)  {line}")
        if f > 1 and "accuracy" in agg:
            print(f"       Δacc={agg['accuracy'][0] - base_val['accuracy']:.4f}  "
                  f"RER={rer(base_val['accuracy'], agg['accuracy'][0]):+.1f}%")

    # ---- 选倍数：分类看 acc，回归看 mae
    if target == "moca":
        best = min(rows, key=lambda r: r["metrics"]["mae"][0])
    else:
        best = max(rows, key=lambda r: r["metrics"]["accuracy"][0])
    print(f"\n[选倍数] factor={best['factor']}（val 上最优）")

    # ---- test 只评一次
    summary = {"dataset": ds, "target": target, "n_train": len(train),
               "n_val": len(val), "n_test": (len(test) if test else 0),
               "n_synth": len(synth), "vocab": int(vocab),
               "val_scan": rows, "chosen_factor": best["factor"]}
    if test:
        print(f"\n=== 测试集（只评一次，factor={best['factor']}）===")
        add = sample_synth(synth, best["n_add"], seeds[0], target) if best["n_add"] else []
        pred_t0, prob_t0, _ = fit_predict(train, test, target, seed=seeds[0], vec=VEC)
        pred_t1, prob_t1, _ = fit_predict(train + add, test, target, seed=seeds[0], vec=VEC)
        if target == "moca":
            m0, m1 = reg_metrics(y_test, pred_t0), reg_metrics(y_test, pred_t1)
            for k in m0:
                print(f"  {k:9s}: {m0[k]:.4f} -> {m1[k]:.4f}")
            summary["test"] = {"base": m0, "aug": m1}
        else:
            row = report_table(y_test, pred_t0, pred_t1, n_boot=n_boot,
                               prob_base=prob_t0, prob_aug=prob_t1)
            print(format_report(row, name=f"factor={best['factor']}"))
            summary["test"] = row

    if not args.no_save:
        out = paths["out_root"] / "exp1" / f"eval_{ds}_{target}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_text_aug.yaml")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--target", default="binary", choices=["label", "binary", "moca"])
    ap.add_argument("--synth", default=None, help="合成样本 jsonl（默认 filtered_<ds>.jsonl）")
    ap.add_argument("--factors", type=float, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--bootstrap", type=int, default=None)
    ap.add_argument("--vec", default="char", choices=["char", "word"])
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
