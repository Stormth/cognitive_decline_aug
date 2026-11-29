"""数据完整性检查：数据不拷贝，所以每次长跑前先确认外部依赖还在。

检查四件事：
  1. 每个 processed 数据集的 audio_path 是否都存在（共享盘可能被清理/改权限）
  2. 文件大小是否为 0（截断的文件）
  3. official_split 是否 subject-disjoint
  4. 每条记录的 transcript / label / moca 是否为空

用法（集群，项目根）：
    python -m scripts.check_data                 # 全部数据集
    python -m scripts.check_data --dataset tjuad_2_1
    python -m scripts.check_data --audio-only    # 只查音频存在性，不读文本字段
"""
import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.common.config import load_paths
from src.common.io import read_jsonl


def check_one(name, base, check_audio=True):
    all_p = base / "all.jsonl"
    if not all_p.exists():
        return None
    recs = read_jsonl(all_p)
    problems = []
    missing = zero = 0
    first_missing = None
    if check_audio:
        for r in recs:
            p = r.get("audio_path")
            if not p:
                continue
            if not os.path.exists(p):
                missing += 1
                first_missing = first_missing or p
            elif os.path.getsize(p) == 0:
                zero += 1

    empty_text = sum(1 for r in recs if not (r.get("transcript") or "").strip())
    no_label = sum(1 for r in recs if r.get("label") is None)
    no_moca = sum(1 for r in recs if r.get("moca") is None)

    # speaker 泄漏检查
    leak = 0
    off = base / "official_split.jsonl"
    if off.exists():
        seen = defaultdict(set)
        by_id = {r["sample_id"]: r for r in recs}
        for s in read_jsonl(off):
            r = by_id.get(s["sample_id"])
            if r:
                seen[r["speaker"]].add(s["split"])
        leak = sum(1 for sp, ss in seen.items() if len(ss) > 1)

    # 音频体积（估算每秒读取成本）
    total_gb = 0.0
    if check_audio:
        for r in recs[:200]:
            p = r.get("audio_path") or ""
            if os.path.exists(p):
                total_gb += os.path.getsize(p)
        total_gb = total_gb / 200 * len(recs) / 1e9

    print(f"\n[{name}] n={len(recs)} 类别={dict(sorted(Counter(r['label'] for r in recs).items()))}")
    print(f"  audio_path 缺失: {missing}  空文件: {zero}  估算总音频: {total_gb:.1f} GB")
    if first_missing:
        print(f"  首个缺失: {first_missing}")
    print(f"  空转录: {empty_text}  无 label: {no_label}  无 MoCA: {no_moca}  speaker 泄漏: {leak}")

    if missing or zero or leak:
        problems.append(f"{name}: missing={missing} zero={zero} leak={leak}")
    return problems


def main(args):
    paths = load_paths()
    root = Path(paths["data_root"]) / "processed"
    if args.dataset:
        names = [args.dataset]
    else:
        names = sorted(p.name for p in root.iterdir() if (p / "all.jsonl").exists())
    if not names:
        sys.exit(f"{root} 下没有已处理的数据集，先跑 prepare_*")

    all_problems = []
    for n in names:
        p = check_one(n, root / n, check_audio=not args.audio_only)
        if p is not None:
            all_problems += p

    print("\n" + "=" * 50)
    if all_problems:
        print("发现问题的数据集：")
        for x in all_problems:
            print("  - " + x)
        sys.exit(1)
    print(f"全部 {len(names)} 个数据集检查通过")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--audio-only", action="store_true")
    main(ap.parse_args())
