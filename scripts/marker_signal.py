"""文本级认知信号的测量：哪个 hand-crafted 标记真的能区分标签。

动机（README C14/C15）：v1–v3 一直在"把 filler/repetition 调到真实分布"，
但从没验证过这两个标记本身有没有判别力。这个脚本就是那次验证，
可重复、可审查，结论直接决定控制轴选谁。

输出三块：
1. 逐标记：正常/受损均值、Cohen's d、Welch t、单特征 AUC、与 MoCA 的 Spearman
2. 逐原子：命中率与组间差异（图片描述的内容覆盖）
3. 方向检查：显著但方向与临床预期相反的标记会被标出来（filler 就是这么被发现的）

运行：
    python scripts/marker_signal.py --dataset tjuad_2_1
    python scripts/marker_signal.py --dataset adress --target label
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.atoms import ATOM_KEYS, ATOMS, atom_hits
from src.data.dataset import load_records
from src.data.markers import extract_markers


def _welch(a, b):
    from scipy import stats
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    t = stats.ttest_ind(a, b, equal_var=False)
    return float(t.statistic), float(t.pvalue)


def _d(a, b):
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else np.nan
    return float((b.mean() - a.mean()) / max(sd, 1e-9))


def _auc(y, v):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(v)) < 2 or len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, v))


def _rho(v, m):
    from scipy import stats
    if len(np.unique(v)) < 2:
        return np.nan, np.nan
    r = stats.spearmanr(v, m)
    return float(r.correlation), float(r.pvalue)


def main(args):
    recs = [r for r in load_records(args.dataset) if (r.get("transcript") or "").strip()]
    if args.target == "moca":
        recs = [r for r in recs if r.get("moca") is not None]
    y = np.array([0 if int(r.get("label", 0)) == 0 else 1 for r in recs])
    has_moca = all(r.get("moca") is not None for r in recs)
    moca = np.array([float(r["moca"]) for r in recs]) if has_moca else None

    # ---- 逐标记（按每 100 字归一）
    rows = []
    for r in recs:
        t = r["transcript"]
        m = extract_markers(t, args.lang)
        n = max(len(t), 1)
        d = {k: v / n * 100 for k, v in m.items() if k != "_nwords"}
        d["_chars"] = n
        d["_atoms"] = len(atom_hits(t))
        rows.append(d)
    keys = [k for k in rows[0] if not k.startswith("_")]

    print(f"[data] {args.dataset} n={len(recs)}  正常 {int((y==0).sum())} / 受损 {int((y==1).sum())}")
    print(f"\n{'feature':22} {'norm':>8} {'imp':>8} {'d':>6} {'p':>9} {'AUC':>6} "
          f"{'rhoMoCA':>8} {'p_moca':>9}  方向")
    table = {}
    for k in keys + ["_chars", "_atoms"]:
        v = np.array([r[k] for r in rows], float)
        a, b = v[y == 0], v[y == 1]
        d = _d(a, b)
        _, p = _welch(a, b)
        auc = _auc(y, v)
        rho, pr = _rho(v, moca) if moca is not None else (np.nan, np.nan)
        # 方向标记：AUC<0.5 表示"受损更低"，与"受损更差"的临床预期同向才算 OK
        flag = ""
        if not np.isnan(p) and p < 0.05:
            flag = "受损更低" if auc < 0.5 else "受损更高"
            if k in ("filler", "repetition"):
                flag += "  ⚠与预期相反"
        print(f"{k:22} {a.mean():8.2f} {b.mean():8.2f} {d:6.2f} {p:9.2e} {auc:6.3f} "
              f"{rho:8.3f} {pr:9.2e}  {flag}")
        table[k] = {"norm": float(a.mean()), "imp": float(b.mean()), "d": d,
                    "p": float(p), "auc": auc, "rho_moca": rho, "p_moca": float(pr)}

    # ---- 逐原子
    print(f"\n{'atom':12} {'命中率':>7} {'正常':>7} {'受损':>7} {'p':>9} {'AUC':>6}")
    atom_tab = {}
    for k in ATOM_KEYS:
        h = np.array([1.0 if k in atom_hits(r["transcript"]) else 0.0 for r in recs])
        _, p = _welch(h[y == 0], h[y == 1])
        auc = _auc(y, h)
        print(f"{ATOMS[k][0]:12} {h.mean():7.2f} {h[y==0].mean():7.2f} "
              f"{h[y==1].mean():7.2f} {p:9.3f} {auc:6.3f}")
        atom_tab[k] = {"name": ATOMS[k][0], "hit": float(h.mean()),
                       "norm": float(h[y == 0].mean()), "imp": float(h[y == 1].mean()),
                       "p": float(p), "auc": auc}

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"dataset": args.dataset, "n": len(recs), "markers": table, "atoms": atom_tab},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[out] {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--target", default="binary", choices=["binary", "moca"])
    ap.add_argument("--lang", default="zh")
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
