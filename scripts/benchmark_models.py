"""统一模型 benchmark（TJU-AD，同一 speaker 分组 CV）。

目的：把"现有模型"放到同一基线、同一划分、同一指标下对比，再叠加改进项（四任务聚合）。
所有臂使用 **同一批 291 个 common speakers**（4 个任务都有），5 折×5 重复。

臂：
- text_tfidf       : 字符 TF-IDF + LinearSVC（task 2_1）
- text_bert_zh     : bert-base-chinese 冻结均值池化 + LinearSVC（task 2_1）
- audio_temporal   : 61 维时序特征 + LinearSVC
- audio_w2v        : wav2vec2-base mean+std(1536) + LinearSVC
- fusion_temporal  : text_tfidf 与 audio_temporal 的分数 z-score 后等权融合
- fusion_w2v       : text_tfidf 与 audio_w2v 的分数融合
- p3_ensemble      : 4 个任务的 text_tfidf 分数 z-score 后等权融合（改进项）

用法：
    python -m scripts.benchmark_models --dataset tjuad_2_1 --target binary \
        --out outputs/exp0/benchmark_tjuad.json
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

TASKS = ["tjuad_1", "tjuad_2_1", "tjuad_2_2", "tjuad_2_3"]
CACHE = Path("/work/2026/guotianhang/cognitive_decline_aug/outputs/cache")


def load_common():
    from src.data.dataset import load_records
    by = {}
    for t in TASKS:
        for r in load_records(t):
            by.setdefault(str(r["speaker"]), {})[t] = r
    common = sorted(k for k, v in by.items() if all(t in v for t in TASKS))
    return common, by


def load_cache_npz(pattern):
    hits = sorted(CACHE.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"缓存匹配 {pattern}: {len(hits)} 个（期望 1）")
    return np.load(hits[0])["X"]


def audio_matrix(recs_all, common, by, pattern):
    X = load_cache_npz(pattern)
    idx = {r["sample_id"]: i for i, r in enumerate(recs_all)}
    return np.vstack([X[idx[by[k]["tjuad_2_1"]["sample_id"]]] for k in common])


def bert_embeddings(texts, cache_path):
    if Path(cache_path).exists():
        return np.load(cache_path)["X"]
    import torch
    from transformers import AutoModel, AutoTokenizer
    snap = sorted(Path("/work/2026/guotianhang/.cache/huggingface/hub/"
                       "models--bert-base-chinese/snapshots").glob("*/"))[0]
    tok = AutoTokenizer.from_pretrained(str(snap))
    model = AutoModel.from_pretrained(str(snap))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            batch = texts[i:i + 16]
            enc = tok(batch, padding=True, truncation=True, max_length=256,
                      return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            out.append(emb.cpu().numpy())
    X = np.vstack(out)
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X)
    return X


def zfit(s_tr, s_va):
    mu, sd = float(np.mean(s_tr)), float(np.std(s_tr) + 1e-9)
    return (s_tr - mu) / sd, (s_va - mu) / sd


def fit_text(texts_tr, ytr, texts_va, C=1.0, max_features=50000, min_df=2, vec="char"):
    from sklearn.svm import LinearSVC
    vz = make_vec(max_features=max_features, min_df=min_df, vec=vec)
    Xtr = vz.fit_transform(texts_tr)
    Xva = vz.transform(texts_va)
    clf = LinearSVC(C=C, dual=True, max_iter=8000).fit(Xtr, ytr)
    return clf.decision_function(Xtr), clf.decision_function(Xva)


def fit_dense(Xtr, ytr, Xva, C=0.1):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.svm import LinearSVC
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LinearSVC(C=C, dual=True, max_iter=8000))
    model.fit(Xtr, ytr)
    return model.decision_function(Xtr), model.decision_function(Xva)


def main(args):
    from sklearn.model_selection import StratifiedKFold
    from scipy.stats import wilcoxon
    from src.data.dataset import load_records

    common, by = load_common()
    y = np.array([_y(by[k]["tjuad_2_1"], args.target) for k in common])
    n = len(common)
    print(f"[data] common={n} pos_rate={y.mean():.3f}")

    texts = {t: [by[k][t].get("transcript") or "" for k in common] for t in TASKS}
    recs21 = load_records("tjuad_2_1")
    Xtmp = audio_matrix(recs21, common, by, "acoustic_tjuad_2_1_temporal_v1|relative|8_*.npz")
    Xw2v = audio_matrix(recs21, common, by, "audio_tjuad_2_1_facebook_wav2vec2-base-960h|mean_std_*.npz")
    Xbert = bert_embeddings(texts["tjuad_2_1"],
                            CACHE / "bert_zh_tjuad_2_1_mean.npz")
    print(f"[feat] temporal={Xtmp.shape} w2v={Xw2v.shape} bert={Xbert.shape}")

    arms = ["text_tfidf", "text_bert_zh", "audio_temporal", "audio_w2v",
            "fusion_temporal", "fusion_w2v", "p3_ensemble"]
    pooled = {a: {"y": [], "s": []} for a in arms}
    folds_of = {a: [] for a in arms}

    for rep in range(args.repeats):
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + rep)
        for tr, va in skf.split(np.zeros(n), y):
            ytr, yva = y[tr], y[va]
            s = {}

            # text_tfidf (2_1)
            tx = texts["tjuad_2_1"]
            s["text_tfidf"] = fit_text([tx[i] for i in tr], ytr, [tx[i] for i in va],
                                       args.clf_c)[1]
            # text_bert_zh
            st, sv = fit_dense(Xbert[tr], ytr, Xbert[va], C=0.1)
            s["text_bert_zh"] = zfit(st, sv)[1]
            # audio
            st, sv = fit_dense(Xtmp[tr], ytr, Xtmp[va], C=0.1)
            s["audio_temporal"] = zfit(st, sv)[1]
            st, sv = fit_dense(Xw2v[tr], ytr, Xw2v[va], C=0.01)
            s["audio_w2v"] = zfit(st, sv)[1]
            # fusion（用 text_tfidf 的 train 分数做 z-score，需重取）
            st_t, sv_t = fit_text([tx[i] for i in tr], ytr, [tx[i] for i in va], args.clf_c)
            zt = zfit(st_t, sv_t)[1]
            s["fusion_temporal"] = 0.5 * zt + 0.5 * s["audio_temporal"]
            s["fusion_w2v"] = 0.5 * zt + 0.5 * s["audio_w2v"]
            # p3：4 个任务的 text_tfidf 分数平均
            zs = []
            for t in TASKS:
                tt = texts[t]
                st, sv = fit_text([tt[i] for i in tr], ytr, [tt[i] for i in va], args.clf_c)
                zs.append(zfit(st, sv)[1])
            s["p3_ensemble"] = np.mean(zs, axis=0)

            for a in arms:
                ss = np.asarray(s[a])
                pooled[a]["y"].extend(yva.tolist())
                pooled[a]["s"].extend(ss.tolist())
                folds_of[a].append(bin_metrics(yva, (ss > 0).astype(int), ss))

    table = {}
    for a in arms:
        d = pooled[a]
        table[a] = bin_metrics(np.array(d["y"]), (np.array(d["s"]) > 0).astype(int),
                               np.array(d["s"]))

    print(f"\n=== TJU-AD benchmark / {args.target} / {args.folds}×{args.repeats} "
          f"/ n={n} ===")
    for a in arms:
        print(f"{a:16s} acc={table[a]['accuracy']:.3f} mcc={table[a]['mcc']:.3f} "
              f"auc={table[a]['auc']:.3f}")

    print("\n=== 逐折配对（vs text_tfidf）===")
    base = folds_of["text_tfidf"]
    paired = {}
    for a in arms:
        if a == "text_tfidf":
            continue
        nf = min(len(base), len(folds_of[a]))
        row = {}
        for k in ("accuracy", "mcc", "auc"):
            x = np.array([m[k] for m in folds_of[a][:nf]], float)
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
            print(f"  {a:16s} Δ{k:9s} {np.mean(d):+.3f} p={p:.4f}{star}")
        paired[a] = row

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"dataset": args.dataset, "target": args.target, "n": n,
             "folds": args.folds, "repeats": args.repeats,
             "table": table, "paired_vs_text_tfidf": paired},
            ensure_ascii=False, indent=2), encoding="utf-8")
        md = ["| model | acc | MCC | AUC |", "|---|---|---|---|"]
        for a in arms:
            md.append(f"| {a} | {table[a]['accuracy']:.3f} | {table[a]['mcc']:.3f} "
                      f"| {table[a]['auc']:.3f} |")
        (Path(args.out).parent / "benchmark_tjuad.md").write_text(
            "\n".join(md) + "\n", encoding="utf-8")
        print(f"已写入 {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--target", default="binary", choices=["binary", "label", "moca"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clf-c", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
