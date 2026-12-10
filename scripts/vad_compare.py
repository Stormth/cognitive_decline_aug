"""VAD 口径对照：同一数据集在 relative / floor / absolute 下，
停顿族特征的方向、显著性与单特征 AUC 是否一致（README C1/C2 与 P2 的岔路）。

用法：
    python -m scripts.vad_compare --dataset tjuad_2_1 \
        --reports outputs/exp0/acoustic_report_rel.json \
                  outputs/exp0/acoustic_report_floor.json \
                  outputs/exp0/acoustic_report_abs.json \
        --names relative floor absolute --out outputs/exp0/vad_compare_tjuad.json

输入是 `scripts/acoustic_report.py` 的输出（list of {feature, rho_moca, p, cohens_d, auc}）。
"""
import argparse
import json
from pathlib import Path

import numpy as np

# 停顿族：A1 关注"这些特征是不是录音条件伪影"
PAUSE_FAMILY = [
    "speech_ratio", "pause_ratio", "n_pauses", "pause_rate_per_min",
    "pause_mean", "pause_median", "pause_max", "pause_std",
    "n_long_pauses", "long_pause_ratio", "n_very_long_pauses",
    "onset_latency", "trailing_silence",
]
# 核心项：效应量最大、被论文引用的那几个；边缘项（rate/onset/trailing）本来就接近 0.5
CORE_PAUSE = ["speech_ratio", "pause_ratio", "pause_mean", "pause_median", "long_pause_ratio"]


def load(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return {r["feature"]: r for r in rows}


def sign(x):
    return 0 if abs(x) < 1e-9 else (1 if x > 0 else -1)


def main(args):
    reports = [load(p) for p in args.reports]
    if len(reports) != len(args.names):
        raise SystemExit("--reports 与 --names 数量必须一致")
    feats = list(reports[0])

    summary = []
    for f in feats:
        row = {"feature": f, "family": "pause" if f in PAUSE_FAMILY else "other"}
        for name, rep in zip(args.names, reports):
            r = rep.get(f, {})
            row[name] = {"rho": r.get("rho_moca"), "p": r.get("p"), "auc": r.get("auc")}
        rhos = [row[n]["rho"] for n in args.names]
        aucs = [row[n]["auc"] for n in args.names]
        ps = [row[n]["p"] for n in args.names]
        if all(isinstance(x, (int, float)) and np.isfinite(x) for x in rhos):
            # 有连续目标：用 rho 的方向与显著性
            row["metric_used"] = "rho"
            row["sign_consistent"] = len({sign(x) for x in rhos}) == 1
            row["sig_all"] = all(isinstance(p, (int, float)) and p < 0.05 for p in ps)
            row["sig_any"] = any(isinstance(p, (int, float)) and p < 0.05 for p in ps)
        elif all(isinstance(x, (int, float)) and np.isfinite(x) for x in aucs):
            # 只有二分类标签（如 ADReSS 无 MoCA）：用 AUC 偏离 0.5 的方向
            row["metric_used"] = "auc"
            row["sign_consistent"] = len({sign(x - 0.5) for x in aucs}) == 1
            row["sig_all"] = row["sig_any"] = None
        else:
            row["metric_used"] = None
            row["sign_consistent"] = row["sig_all"] = row["sig_any"] = None
        summary.append(row)

    pauses = [r for r in summary if r["family"] == "pause"]
    print(f"\n=== VAD 对照：{args.dataset} ===")
    print(f"{'feature':22s} " + "  ".join(f"{n:>22s}" for n in args.names))
    for r in pauses:
        cells = []
        for n in args.names:
            v = r[n]
            rho = v["rho"]
            p = v["p"]
            auc = v["auc"]
            if r.get("metric_used") == "auc":
                cells.append("—".rjust(22) if auc is None else
                             f"AUC={auc:.3f}".rjust(22))
            else:
                cells.append("—".rjust(22) if rho is None else
                             f"{rho:+.3f} p={p:.3f}".rjust(22))
        flag = "OK" if r["sign_consistent"] else "方向不一致"
        print(f"{r['feature']:22s} " + "  ".join(cells) + f"  [{flag}]")

    n_pause = len(pauses)
    n_consist = sum(1 for r in pauses if r["sign_consistent"])
    n_sig_any = sum(1 for r in pauses if r["sig_any"])
    n_sig_all = sum(1 for r in pauses if r["sig_all"])
    core = [r for r in pauses if r["feature"] in CORE_PAUSE]
    n_core = len(core)
    n_core_consist = sum(1 for r in core if r["sign_consistent"])
    metric_used = next((r["metric_used"] for r in pauses if r.get("metric_used")), None)
    print(f"\n停顿族 {n_pause} 项（判据={metric_used}）：方向一致 {n_consist}/{n_pause}，"
          f"至少一种口径显著 {n_sig_any}/{n_pause}，三种都显著 {n_sig_all}/{n_pause}")
    print(f"核心项 {n_core} 项：方向一致 {n_core_consist}/{n_core}")
    if n_core_consist == n_core and n_core > 0:
        verdict = "核心停顿特征跨 VAD 口径方向一致（边缘项可能不稳）"
    elif n_consist == n_pause:
        verdict = "VAD 口径不改变方向"
    else:
        verdict = "核心停顿特征方向不一致，需在论文中控制录音条件"
    print(f"判定：{verdict}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"dataset": args.dataset, "names": args.names, "metric_used": metric_used,
             "n_pause": n_pause, "n_sign_consistent": n_consist,
             "n_core": n_core, "n_core_consistent": n_core_consist,
             "n_sig_all": n_sig_all, "n_sig_any": n_sig_any,
             "verdict": verdict, "rows": summary},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--reports", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
