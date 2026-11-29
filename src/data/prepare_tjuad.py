"""TJU-AD（中文，天津大学采集）-> 标准 JSONL。

数据位置：/work/shared/dataset/AD/TJU-AD（集群共享盘，只读；本仓库只建软链）

为什么它是中文主线的第一选择：
  - 388 位被试，MoCA 8~30 连续分（1383/1432 条有分）
  - 三分类标签 0=正常 / 1=MCI / 2=痴呆，与 MoCA 严格单调对应
  - 每个被试同时有音频 + ASR 转录，且有官方 subject-level train/val/test 划分
  - 4 个任务：task_1 自我介绍；task_2_{1,2,3} 图片描述（最接近 Cookie Theft）

产出（写到 <data_root>/processed/tjuad_<task>/）：
  all.jsonl            全量记录
  official_split.jsonl sample_id -> split（若官方划分文件存在）
  manifest.json        计数、标签分布、MoCA 统计、缺失转录数

记录字段：
  sample_id, speaker, transcript, label(0/1/2), label_bin(0 vs ≥1),
  moca(float|None), age, sex, edu, task, audio_path, split

运行：
    python -m src.data.prepare_tjuad --raw_dir data/raw/tjuad --task 2_1
    python -m src.data.prepare_tjuad --raw_dir data/raw/tjuad --task all --dry-run
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

META = "data_process/metadata/ch_metadata_clean.csv"
TRANS = "data_process/metadata/ch_metadata_with_transcriptions_cleaned.csv"
SPLIT_DIR = "data_process/splits"

TASK_DIR = {"1": "task_1", "2_1": "task_2_1", "2_2": "task_2_2", "2_3": "task_2_3"}
TASK_NAME = {
    "1": "self_intro",
    "2_1": "picture_desc_1",
    "2_2": "picture_desc_2",
    "2_3": "picture_desc_3",
}


def _read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _resolve_raw(raw_dir, data_root):
    """容错：raw/tjuad、data/raw/tjuad、绝对路径都能解析到同一处。

    有人习惯写 data/raw/xxx（相对仓库根），有人写 raw/xxx（相对 data_root），
    这里按"哪个存在用哪个"的顺序兜住，避免拼出 data/data/raw/xxx。
    """
    p = Path(raw_dir)
    if p.is_absolute():
        return p
    data_root = Path(data_root)
    for cand in (data_root / p, data_root / "raw" / p.name, Path.cwd() / p):
        if cand.exists():
            return cand
    return data_root / p


def _f(x):
    x = (x or "").strip()
    if not x:
        return None
    try:
        return float(x)
    except ValueError:
        return None


def _clean_text(t):
    """ASR 文本清洗：去 BOM/零宽、合并空白，保留标点（不流畅标记要看标点）。"""
    if not t:
        return ""
    t = t.replace("\ufeff", "").replace("\u200b", "")
    t = re.sub(r"[ \t\r\n]+", " ", t).strip()
    return t


def task_of(row):
    """把 (task_code, sub_task_code) 映射成 task 键，如 ('02','01') -> '2_1'。"""
    tc = (row.get("task_code") or "").strip()
    st = (row.get("sub_task_code") or "").strip()
    if tc == "01":
        return "1"
    if tc == "02":
        key = f"2_{int(st)}" if st.isdigit() else None
        return key if key in TASK_DIR else None
    return None


def build_index(raw_dir, tasks):
    """返回 (records, split_map)。

    records 只保留 label_3class ∈ {0,1,2}（-1 为未评估，剔除但计数）；task 过滤在前。
    split_map: sample_id -> train/val/test，来自官方 splits/task_*/{train,val,test}.csv
    """
    raw = Path(raw_dir)
    meta = _read_csv(raw / META)
    trans = {r["rel_path"]: _clean_text(r.get("transcription", "")) for r in _read_csv(raw / TRANS)}

    # 官方划分：同一任务目录下三个文件，按 rel_path 对齐
    split_map, split_src = {}, {}
    for t in tasks:
        d = raw / SPLIT_DIR / TASK_DIR[t]
        if not d.is_dir():
            continue
        for name in ("train", "val", "test"):
            p = d / f"{name}.csv"
            if not p.exists():
                continue
            for r in _read_csv(p):
                split_map[r["rel_path"]] = name
                split_src[r["rel_path"]] = t

    records, dropped = [], Counter()
    for r in meta:
        t = task_of(r)
        if t is None or t not in tasks:
            continue
        lab = (r.get("label_3class") or "").strip()
        if lab not in ("0", "1", "2"):
            dropped["no_label"] += 1
            continue
        text = trans.get(r["rel_path"], "")
        if not text:
            dropped["empty_transcript"] += 1
            continue
        rel = r["rel_path"]
        rec = {
            "sample_id": rel,
            "speaker": str(r.get("user_id") or "").strip(),
            "transcript": text,
            "text": text,          # 兼容不同 loader 的字段名
            "label": int(lab),
            "label_bin": 0 if lab == "0" else 1,
            "moca": _f(r.get("moca_score")),
            "age": _f(r.get("年龄")),
            "sex": (r.get("性别") or "").strip(),
            "edu": (r.get("受教育程度") or "").strip(),
            "task": t,
            "task_name": TASK_NAME[t],
            "rel_path": rel,
            "audio_path": r.get("file_path") or str(Path(raw_dir) / rel),
        }
        # 官方划分只在同一任务内有效；跨任务合并时用 split_src 限定
        if split_map.get(rel) and split_src.get(rel) == t:
            rec["split"] = split_map[rel]
        records.append(rec)

    # 同一被试同一任务若有多条（重复采集），只留文件最大的那条，避免同人重复计权
    by_key = {}
    for rec in records:
        key = (rec["speaker"], rec["task"])
        prev = by_key.get(key)
        if prev is None:
            by_key[key] = rec
            continue
        dropped["dup_speaker_task"] += 1
        if len(rec["transcript"]) > len(prev["transcript"]):
            by_key[key] = rec
    records = list(by_key.values())
    records.sort(key=lambda x: (x["task"], x["sample_id"]))
    return records, split_map, dropped


def check_split(records):
    """官方划分必须 subject-disjoint，且不丢人。"""
    seen = {}
    for r in records:
        s = r.get("split")
        if not s:
            continue
        sp = r["speaker"]
        if sp in seen and seen[sp] != s:
            raise ValueError(f"官方划分 speaker 泄漏：{sp} 同时出现在 {seen[sp]} 与 {s}")
        seen[sp] = s
    return dict(Counter(r.get("split", "none") for r in records))


def to_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(args):
    tasks = list(TASK_DIR) if args.task == "all" else [args.task]
    for t in tasks:
        if t not in TASK_DIR:
            sys.exit(f"未知任务 {t}，可选 {list(TASK_DIR)} 或 all")

    if args.dry_run:
        print(f"[dry-run] 将处理 tasks={tasks}，raw_dir={args.raw_dir}")
        print("[dry-run] 本机无数据，跳过实际读写")
        return

    from ..common.config import load_paths
    paths = load_paths()
    raw = _resolve_raw(args.raw_dir, paths["data_root"])
    print(f"raw_dir -> {raw}")

    for t in tasks:
        records, _, dropped = build_index(raw, tasks=[t])
        if not records:
            print(f"[warn] task {t} 无记录，跳过")
            continue
        # 关键：官方划分是逐任务的，跨任务混跑时只有当前任务的记录带 split
        split_cnt = check_split(records)
        name = f"tjuad_{t}"
        out = paths["data_root"] / "processed" / name
        to_jsonl(out / "all.jsonl", records)
        off = [{"sample_id": r["sample_id"], "split": r["split"]}
               for r in records if r.get("split")]
        if off:
            to_jsonl(out / "official_split.jsonl", off)

        moca = [r["moca"] for r in records if r["moca"] is not None]
        nchar = sorted(len(r["transcript"]) for r in records)
        manifest = {
            "dataset": name,
            "source": str(raw),
            "task": t,
            "task_name": TASK_NAME[t],
            "n_samples": len(records),
            "n_speakers": len({r["speaker"] for r in records}),
            "label_3class": dict(sorted(Counter(r["label"] for r in records).items())),
            "label_bin": dict(sorted(Counter(r["label_bin"] for r in records).items())),
            "split": split_cnt,
            "moca": ({"n": len(moca), "min": min(moca), "max": max(moca),
                      "mean": round(sum(moca) / len(moca), 2)} if moca else None),
            "transcript_chars": {"min": nchar[0], "median": nchar[len(nchar) // 2],
                                 "max": nchar[-1]},
            "dropped": dict(dropped),
            "notes": [
                "label_3class: 0=认知正常, 1=MCI, 2=痴呆（由评测建议+MoCA范围确定）",
                "转录为 ASR（Whisper/SenseVoice）产出，非人工标注；不流畅标记不可靠",
                "audio_path 指向 /work/shared 只读路径，未复制",
            ],
        }
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
        print(f"[{name}] n={len(records)} speakers={manifest['n_speakers']} "
              f"labels={manifest['label_3class']} split={split_cnt} "
              f"moca_mean={manifest['moca']['mean'] if manifest['moca'] else '-'} "
              f"chars_median={manifest['transcript_chars']['median']}")
        print(f"  -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="raw/tjuad")
    ap.add_argument("--task", default="2_1", help="1 / 2_1 / 2_2 / 2_3 / all")
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
