"""声学特征的可解释性报告：每个特征与认知严重度的关联强度。

用途有两个：
    1. 判断这套手工特征到底有没有信号（而不是分类器在小样本上过拟合）
    2. 论文里"为什么有效"这一节需要给出方向性证据
       （例：长停顿比例与 MoCA 负相关，发音速率与 MoCA 正相关）

统计量：
    rho   : Spearman 秩相关（对非线性单调关系稳健，不假设正态）
    p     : 置换检验 p 值（小样本下比 t 检验可靠）
    d     : Cohen's d，正常 vs 受损二分类的效应量
    AUC   : 单特征区分正常/受损的 AUC（0.5=无信息）

用法：
    python -m scripts.acoustic_report --dataset tjuad_2_1
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load_matrix(dataset, vad_mode="relative", delta_db=None):
    """优先从特征缓存读，没有就算一遍（并写缓存）。

    VAD 口径必须进缓存键，否则换口径会命中旧特征（静默错误）。
    """
    from src.common.feature_cache import audio_items, cached_matrix
    from src.data.acoustic_features import extract_temporal_features
    from src.data.dataset import load_records

    if delta_db is None:
        delta_db = -35.0 if vad_mode == "absolute" else 8.0
    recs = load_records(dataset)
    tag = f"temporal_v1|{vad_mode}|{delta_db:g}"
    X = cached_matrix("acoustic", dataset, tag, audio_items(recs),
                      lambda: extract_temporal_features(recs, vad_mode=vad_mode,
                                                       delta_db=delta_db))
    return recs, X


def spearman_perm(x, y, n_perm=2000, seed=0):
    """Spearman rho + 置换 p 值（避免 scipy 版本差异与正态假设）。"""
    from scipy.stats import rankdata, spearmanr

    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 8 or np.std(x[ok]) == 0:
        return np.nan, np.nan
    x, y = x[ok], y[ok]
    rho = spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    rx = rankdata(x)
    ry = rankdata(y)
    rx = (rx - rx.mean()) / (rx.std() + 1e-12)
    ry = (ry - ry.mean()) / (ry.std() + 1e-12)
    obs = abs(float(np.mean(rx * ry)))
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(ry)
        if abs(float(np.mean(rx * p))) >= obs:
            cnt += 1
    return float(rho), (cnt + 1) / (n_perm + 1)


def cohens_d(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 1e-12 else np.nan


def single_auc(x, y):
    """单特征 AUC（用秩公式，无需 sklearn）。"""
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    if len(np.unique(y)) < 2:
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(x)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main(args):
    from src.data.acoustic_features import FEATURE_NAMES

    recs, X = load_matrix(args.dataset, args.vad_mode, args.vad_db)
    print(f"[{args.dataset}] n={len(recs)} 特征={X.shape[1]} "
          f"VAD={args.vad_mode} delta={args.vad_db}")

    moca = np.array([r.get("moca") if r.get("moca") is not None else np.nan
                     for r in recs], dtype=float)
    ybin = np.array([int(r.get("label_bin", 0 if r.get("label") == 0 else 1))
                     for r in recs])

    rows = []
    for i, name in enumerate(FEATURE_NAMES):
        rho, p = spearman_perm(X[:, i], moca, n_perm=args.perm)
        d = cohens_d(X[:, i][ybin == 1], X[:, i][ybin == 0])
        auc = single_auc(X[:, i], ybin)
        rows.append((name, rho, p, d, auc))

    rows.sort(key=lambda r: -abs(r[1]) if np.isfinite(r[1]) else 1e9)
    print(f"\n{'特征':22s} {'rho(MoCA)':>10s} {'p':>8s} {'d(受损-正常)':>12s} {'单特征AUC':>10s}")
    print("-" * 68)
    for name, rho, p, d, auc in rows:
        star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"{name:22s} {rho:10.3f} {p:8.3f} {d:12.3f} {auc:10.3f} {star}")

    sig = [r for r in rows if r[2] < 0.05]
    print(f"\n显著（p<0.05）特征数：{len(sig)} / {len(rows)}")
    print("注：n=%d 时 Spearman |rho|>%.2f 才在 0.05 水平显著（粗略），"
          "单特征 AUC 只作方向参考，不能替代多变量模型。" % (len(recs), 1.96 / np.sqrt(max(len(recs) - 1, 2))))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            [{"feature": n, "rho_moca": r, "p": p, "cohens_d": d, "auc": a}
             for n, r, p, d, a in rows], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--perm", type=int, default=2000)
    ap.add_argument("--vad-mode", choices=["relative", "floor", "absolute"], default="relative",
                    help="relative=p10+35%%动态范围(旧口径)；floor=p10+delta；absolute=绝对dBFS")
    ap.add_argument("--vad-db", type=float, default=None,
                    help="floor 的 delta_db（默认 8）或 absolute 的 dBFS（默认 -35）")
    ap.add_argument("--out", default="outputs/exp0/acoustic_report.json")
    main(ap.parse_args())
