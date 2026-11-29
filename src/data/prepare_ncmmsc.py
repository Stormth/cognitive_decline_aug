"""NCMMSC2021-AD（中文，HC/MCI/AD 三类）-> 项目统一 JSONL。

原始结构（集群共享目录，只读，见 scripts/setup_shared_data.sh）：
  NCMMSC2021_AD/
    AD_dataset_long/
      train/{HC,MCI,AD}/*.wav        280 条，30–60 s 未切分（官方 train）
      test_have_label/*.wav          119 条，类别编码在文件名前缀
      test_none_label/*.wav          比赛提交用，无标签 -> 跳过
    AD_dataset_6s/                   6 s 切片段（另一条赛道，本轮不用）
    AD_*_test_label.csv              现文件名 <-> 比赛文件名映射（本脚本用不到）

文件名 `AD_F_030807_001.wav` = <诊断>_<性别>_<说话人ID>_<试次>
  → speaker 必须取第 3 段。通用的"取首段"规则会得到 "AD"，导致所有样本
    被当成同一个说话人、subject-disjoint 直接失效，所以这里单独解析。

标签口径（label 同时作为 severity 序数，供"连续严重度"条件使用）：
  HC=0, MCI=1, AD=2
  三种模式：
    three      保留三类（默认）
    ad_vs_hc   丢弃 MCI，做 AD/HC 二分类
    ad_vs_rest AD=1，HC+MCI=0

已知限制（会写进 manifest.json）：
  - 无人工转录 -> transcript 置空；要跑文本轨得先用 --asr 或另配 ASR 结果
  - 无 MMSE/MoCA -> mmse 为 None，严重度只能用三档序数，不能当连续评分回归
  - val 从官方 train 内按 speaker 切（默认 15%），test 保持官方、不参与调参

用法（集群上）：
  python -m src.data.prepare_ncmmsc --raw_dir data/raw/ncmmsc_ad
  python -m src.data.prepare_ncmmsc --raw_dir data/raw/ncmmsc_ad --label-mode ad_vs_hc
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from ..common.config import load_paths
from ..common.io import write_jsonl
from ..common.splits import subject_disjoint_indices

DIAG_TO_LABEL = {"HC": 0, "MCI": 1, "AD": 2}

# 目录名 -> split。test_none_label 故意不收（无标签）
SPLIT_DIRS = (("train", "train"), ("test_have_label", "test"))


def parse_stem(stem):
    """`AD_F_030807_001` -> dict；不合规返回 None。

    少量文件把试次前的下划线写成连字符（`MCI_M_061901-002.wav`），一并接受。
    """
    m = re.match(r"^(HC|MCI|AD)_([MF])_(\d+)[-_](\d+)$", stem.strip(), flags=re.I)
    if not m:
        return None
    return {
        "diagnosis": m.group(1).upper(),
        "gender": m.group(2).upper(),
        "speaker": m.group(3),
        "trial": m.group(4),
    }


def collect(raw_dir, subset="long"):
    root = Path(raw_dir) / f"AD_dataset_{subset}"
    if not root.exists():
        raise FileNotFoundError(f"未找到 {root}，先用 scripts/setup_shared_data.sh 挂载共享数据")
    recs, bad = [], []
    for dirname, split in SPLIT_DIRS:
        d = root / dirname
        if not d.exists():
            print(f"[warn] 缺少 {d}，跳过该 split")
            continue
        for ap in sorted(d.rglob("*.wav")):
            info = parse_stem(ap.stem)
            if info is None:
                bad.append(ap.name)
                continue
            recs.append({
                "sample_id": ap.stem,
                "speaker": info["speaker"],
                "label": DIAG_TO_LABEL[info["diagnosis"]],
                "diagnosis": info["diagnosis"],
                "severity": DIAG_TO_LABEL[info["diagnosis"]],
                "gender": info["gender"],
                "trial": info["trial"],
                "transcript": "",
                "audio_path": str(ap.resolve()),
                "split": split,
                "mmse": None,
                "dataset": "ncmmsc_ad",
            })
    if bad:
        print(f"[warn] {len(bad)} 个文件名不合 <诊断>_<性别>_<ID>_<试次>，已跳过，例：{bad[:3]}")
    return recs


def apply_label_mode(recs, mode):
    if mode == "three":
        return recs
    if mode == "ad_vs_hc":
        keep = [r for r in recs if r["label"] in (0, 2)]
        for r in keep:
            r["label"] = 1 if r["label"] == 2 else 0
        return keep
    if mode == "ad_vs_rest":
        for r in recs:
            r["label"] = 1 if r["label"] == 2 else 0
        return recs
    raise ValueError(f"未知 label-mode: {mode}")


def carve_val(recs, val_frac, seed):
    """官方只有 train/test；从 train 内按 speaker 切 val（不碰 test）。"""
    tr_idx_all = [i for i, r in enumerate(recs) if r["split"] == "train"]
    if not tr_idx_all:
        return recs
    speakers = [recs[i]["speaker"] for i in tr_idx_all]
    tr_local, va_local = subject_disjoint_indices(speakers, val_frac, seed)
    for j in va_local:
        recs[tr_idx_all[j]]["split"] = "val"
    return recs


def main(args):
    paths = load_paths("local" if args.dry_run else None)
    if args.dry_run:
        from ..common.io import make_toy_records
        recs = make_toy_records(n=9, seed=42)
        for i, r in enumerate(recs):
            r["split"] = ["train", "train", "train", "train", "train", "train", "val", "val", "test"][i]
        out = paths["out_root"] / "prepared_toy"
        write_jsonl(recs, out / "all.jsonl")
        print(f"[dry-run] 写出 {len(recs)} 条 toy 记录到 {out}")
        return

    recs = collect(args.raw_dir, args.subset)
    if not recs:
        raise RuntimeError("没收集到任何样本，检查 --raw_dir / --subset")

    recs = apply_label_mode(recs, args.label_mode)
    recs = carve_val(recs, args.val_frac, args.seed)

    # subject-disjoint 断言：train/val/test 两两不重叠
    by = {s: {r["speaker"] for r in recs if r["split"] == s} for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ov = by[a] & by[b]
        if ov:
            raise ValueError(f"speaker 泄漏：{len(ov)} 人同时出现在 {a}/{b}")

    out = paths["data_root"] / "processed" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(recs, out / "all.jsonl")
    write_jsonl([{"sample_id": r["sample_id"], "split": r["split"]} for r in recs],
                out / "official_split.jsonl")

    stats = {
        "source_dir": str(Path(args.raw_dir).resolve()),
        "subset": args.subset,
        "label_mode": args.label_mode,
        "n_total": len(recs),
        "n_speakers": len({r["speaker"] for r in recs}),
        "split_counts": dict(Counter(r["split"] for r in recs)),
        "label_counts": dict(Counter(r["label"] for r in recs)),
        "diagnosis_counts": dict(Counter(r["diagnosis"] for r in recs)),
        "limitations": ["无人工转录（需 ASR）", "无 MMSE/MoCA，严重度仅三档序数", "val 由 train 内切分"],
    }
    (out / "manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"写出 {len(recs)} 条 -> {out}")
    print("  split :", stats["split_counts"])
    print("  诊断  :", stats["diagnosis_counts"])
    print("  说话人:", stats["n_speakers"])
    print("  下一步: python -m src.exp0_baseline.train_text --dataset ncmmsc_ad")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ncmmsc_ad")
    ap.add_argument("--raw_dir", default="data/raw/ncmmsc_ad")
    ap.add_argument("--subset", default="long", choices=["long", "6s"])
    ap.add_argument("--label-mode", default="three", choices=["three", "ad_vs_hc", "ad_vs_rest"])
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
