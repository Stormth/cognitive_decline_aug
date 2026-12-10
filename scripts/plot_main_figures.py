"""生成论文主图（英文标签，避免中文字体缺失）。

用法：
    python -m scripts.plot_main_figures
输出：outputs/figs/*.png|pdf
- fig_text_arms   文本增广臂 ΔAUC 森林图（binary @1.25×）
- fig_vad_core    VAD 三口径下核心停顿特征（TJU-AD rho / ADReSS AUC）
- fig_audio_arms  音频三臂 Δ（absolute VAD @1.5×）
- fig_dose        长度比剂量-反应（若 length_dose_response.json 存在）
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/work/2026/guotianhang/cognitive_decline_aug/outputs")
FIG = OUT / "figs"
FIG.mkdir(parents=True, exist_ok=True)

CORE = ["speech_ratio", "pause_ratio", "pause_mean", "pause_median", "long_pause_ratio"]


def _load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def fig_text_arms():
    specs = [
        ("dup", OUT / "exp1/cv_six_arms.json"),
        ("para", OUT / "exp1/cv_six_arms.json"),
        ("para_inj", OUT / "exp1/cv_six_arms.json"),
        ("pb", OUT / "exp1/cv_six_arms.json"),
        ("pb_inj", OUT / "exp1/cv_six_arms.json"),
        ("v1", OUT / "exp1/cv_six_arms.json"),
        ("v3", OUT / "exp1/cv_six_arms.json"),
        ("atom_raw", OUT / "exp1/cv_raw_arms.json"),
        ("atom_j", OUT / "exp1/cv_atom_scaled.json"),
        ("atom_j2", OUT / "exp1/cv_atom_scaled.json"),
    ]
    order = [a for a, _ in specs]
    vals, ps = {}, {}
    for arm, path in specs:
        if not Path(path).exists():
            continue
        d = _load(path)
        st = d.get("paired_vs_none", {}).get(f"{arm}@1.25")
        if not st:
            continue
        vals[arm] = st["auc"][0]
        ps[arm] = st["auc"][1]
    arms = [a for a in order if a in vals]
    if not arms:
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    y = np.arange(len(arms))
    colors = ["#2ca02c" if vals[a] >= 0 else "#d62728" for a in arms]
    ax.barh(y, [vals[a] for a in arms], color=colors, alpha=.85)
    for i, a in enumerate(arms):
        star = "*" if ps[a] < .05 else ""
        ax.text(vals[a] + (0.001 if vals[a] >= 0 else -0.001), i,
                f"{vals[a]:+.3f}{star}", va="center",
                ha="left" if vals[a] >= 0 else "right", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(arms)
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("ΔAUC vs none (binary, 1.25×, paired per-fold)")
    ax.set_title("Text augmentation arms: no reliable gain")
    ax.margins(x=0.18)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "fig_text_arms.png", dpi=200)
    fig.savefig(FIG / "fig_text_arms.pdf")
    plt.close(fig)


def fig_vad_core():
    tj = _load(OUT / "exp0/vad_compare_tjuad.json")
    ad = _load(OUT / "exp0/vad_compare_adress.json")
    names = tj["names"]

    def matrix(rep, key):
        rows = {r["feature"]: r for r in rep["rows"]}
        return np.array([[rows[f][n][key] for f in CORE] for n in names])

    Mt, Ma = matrix(tj, "rho"), matrix(ad, "auc")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    x = np.arange(len(CORE))
    w = 0.8 / len(names)
    for j, n in enumerate(names):
        axes[0].bar(x + j * w, Mt[j], w, label=n)
        axes[1].bar(x + j * w, Ma[j] - .5, w, label=n)
    for ax, title, ylab in [(axes[0], "TJU-AD (Spearman vs MoCA)", "rho"),
                            (axes[1], "ADReSS (single-feature AUC−0.5)", "AUC−0.5")]:
        ax.set_xticks(x + 0.4 - w / 2)
        ax.set_xticklabels(CORE, rotation=25, ha="right", fontsize=8)
        ax.axhline(0, color="k", lw=.8)
        ax.set_title(title)
        ax.set_ylabel(ylab)
    axes[0].legend(fontsize=7)
    fig.suptitle("Core pause features are robust to VAD choice", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig_vad_core.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "fig_vad_core.pdf", bbox_inches="tight")
    plt.close(fig)


def _parse_audio_log(path):
    """从 ablate_cv_audio 的 stdout 里取 aug@1.5 的 Δ 与 p。"""
    if not Path(path).exists():
        return None
    txt = Path(path).read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"^aug\s+1\.50\s+([+-]?\d\.\d+)\s+p=(\d\.\d+)\S*\s+"
                  r"([+-]?\d\.\d+)\s+p=(\d\.\d+)\S*\s+"
                  r"([+-]?\d\.\d+)\s+p=(\d\.\d+)", txt, re.M)
    if not m:
        return None
    v = [float(x) for x in m.groups()]
    return {"acc": v[0], "acc_p": v[1], "mcc": v[2], "mcc_p": v[3],
            "auc": v[4], "auc_p": v[5]}


def fig_audio_arms():
    arms = {"trim": "cv_abs_trim.log", "extend": "cv_abs_extend.log",
            "noise": "cv_abs_noise.log"}
    data = {a: _parse_audio_log(OUT / "exp2" / f) for a, f in arms.items()}
    data = {a: d for a, d in data.items() if d}
    if not data:
        return
    metrics = [("acc", "ΔAccuracy"), ("mcc", "ΔMCC"), ("auc", "ΔAUC")]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(len(metrics))
    w = 0.8 / len(data)
    for j, (a, d) in enumerate(data.items()):
        ax.bar(x + j * w, [d[m] for m, _ in metrics], w, label=a)
        for k, (m, _) in enumerate(metrics):
            star = "*" if d[f"{m}_p"] < .05 else ""
            ax.text(x[k] + j * w, d[m], f"{d[m]:+.3f}{star}", ha="center",
                    va="bottom" if d[m] >= 0 else "top", fontsize=7)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(x + .4 - w / 2)
    ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_title("Audio arms at 1.5× (absolute VAD)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_audio_arms.png", dpi=200)
    fig.savefig(FIG / "fig_audio_arms.pdf")
    plt.close(fig)


def fig_multitask():
    p = OUT / "exp0/multitask_agg_binary.json"
    if not p.exists():
        return
    d = _load(p)
    order = ["single_tjuad_1", "single_tjuad_2_1", "single_tjuad_2_2",
             "single_tjuad_2_3", "concat", "ensemble"]
    labels = ["task1", "task2_1", "task2_2", "task2_3", "concat", "ensemble"]
    arms = [a for a in order if a in d["table"]]
    labs = [labels[order.index(a)] for a in arms]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(arms))
    w = 0.26
    for j, (k, lab) in enumerate([("accuracy", "Accuracy"), ("mcc", "MCC"), ("auc", "AUC")]):
        vals = [d["table"][a][k] for a in arms]
        ax.bar(x + (j - 1) * w, vals, w, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 0.8)
    ax.set_title("Multi-task aggregation beats any single task")
    ax.legend(fontsize=7, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_multitask.png", dpi=200)
    fig.savefig(FIG / "fig_multitask.pdf")
    plt.close(fig)


def fig_dose():
    p = OUT / "exp1/length_dose_response.json"
    if not p.exists():
        return
    d = _load(p)
    rows = sorted(d["rows"], key=lambda r: r["ratio"])
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for key, lab in [("auc", "ΔAUC"), ("accuracy", "ΔAccuracy"), ("mcc", "ΔMCC")]:
        if key not in rows[0]["paired"]:
            continue
        ys = [r["paired"][key]["delta"] for r in rows]
        ax.plot([r["ratio"] for r in rows], ys, marker="o", label=lab)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel("actual length ratio (smaller = more aggressive rewrite)")
    ax.set_ylabel("Δ vs none")
    ax.set_title("Dose–response of rewrite magnitude")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_dose.png", dpi=200)
    fig.savefig(FIG / "fig_dose.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_text_arms()
    fig_vad_core()
    fig_audio_arms()
    fig_multitask()
    fig_dose()
    print("figures ->", FIG)
    for f in sorted(FIG.glob("*.png")):
        print(" ", f.name)
