"""导入"纯转录"格式的公开数据，产出项目标准 JSONL。

用途：在没有音频、也没有 TalkBank 授权数据时，先用真实转录把
Exp0（文本基线）和 Exp1（文本增广）的链路跑通。

支持的输入格式（自动识别）：
  1) JSON 数组，元素含 instruction/input/output（HF 指令微调格式）
  2) JSONL，每行含 text/transcript + label

⚠️ 重要限制（脚本会写进 manifest.json）：
  这类数据通常没有 speaker ID，本脚本只能把每条样本当作独立说话人，
  因此**无法保证 subject-disjoint**，也无法评估同人泄漏。
  结果只能用于"管线联调"，不能作为论文数字。正式实验必须用
  ADReSS / ADReSSo / Pitt 官方数据（含 speaker 与官方划分）。

用法：
    python -m src.data.import_transcripts \
        --src /path/to/db.json --name pitt_public \
        --val-frac 0.2 --seed 42
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from ..common.config import load_paths
from ..common.io import write_jsonl

DEFAULT_LABEL_MAP = {
    "dementia": 1, "ad": 1, "alzheimer": 1, "alzheimers": 1, "adrd": 1,
    "control": 0, "hc": 0, "healthy": 0, "normal": 0, "cn": 0,
}


def _normalize_text(s: str) -> str:
    """清理转录：压空白、去首尾、去掉句首零散标点。"""
    s = re.sub(r"\s+", " ", (s or "")).strip()
    s = re.sub(r"^[\s\.\,\;\:\-]+", "", s)
    return s


def _read_items(src: Path):
    """读入并统一的记录列表。"""
    raw = src.read_text(encoding="utf-8", errors="ignore")
    if src.suffix.lower() in (".jsonl", ".ndjson"):
        items = [json.loads(l) for l in raw.splitlines() if l.strip()]
    else:
        data = json.loads(raw)
        items = data if isinstance(data, list) else data.get("data", [])
    if not items:
        raise RuntimeError(f"{src} 中未解析到任何记录")
    return items


def _to_pair(item):
    """把一条原始记录转成 (text, label_str)。"""
    # 指令微调格式
    if "input" in item and "output" in item:
        return item["input"], item["output"]
    text = item.get("text") or item.get("transcript") or item.get("sentence")
    label = item.get("label") or item.get("diagnosis") or item.get("class")
    return text, label


def main(args):
    src = Path(args.src)
    if not src.exists():
        raise FileNotFoundError(f"输入文件不存在：{src}")

    label_map = dict(DEFAULT_LABEL_MAP)
    if args.label_map:
        label_map.update(json.loads(args.label_map))

    items = _read_items(src)
    recs, skipped = [], 0
    for i, it in enumerate(items):
        text, lab = _to_pair(it)
        text = _normalize_text(text)
        if not text or lab is None:
            skipped += 1
            continue
        key = str(lab).strip().lower()
        if key not in label_map:
            skipped += 1
            continue
        sid = f"{args.prefix}{i:04d}"
        recs.append({
            "sample_id": sid,
            "speaker": sid,          # 无真实 speaker：逐条独立，见文件头警告
            "label": int(label_map[key]),
            "transcript": text,
            # 该数据集无音频；文本轨不看此字段，音频轨会跳过
            "audio_path": "",
            "split": "train",
            "mmse": it.get("mmse"),
        })

    if not recs:
        raise RuntimeError("没有解析出任何有效记录，请检查字段名与 label 取值")

    # 固定种子的分层划分（正负样本各自切）
    rng = random.Random(args.seed)
    for lab in (0, 1):
        idx = [i for i, r in enumerate(recs) if r["label"] == lab]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * args.val_frac)))
        for j in idx[:n_val]:
            recs[j]["split"] = "val"

    out = load_paths()["data_root"] / "processed" / args.name
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(recs, out / "all.jsonl")
    write_jsonl([{"sample_id": r["sample_id"], "split": r["split"]} for r in recs],
                out / "official_split.jsonl")

    # 记录来源与限制，避免以后误把这些数字当正式结果
    manifest = {
        "source_file": str(src),
        "dataset": args.name,
        "n_records": len(recs),
        "skipped": skipped,
        "label_dist": dict(Counter(r["label"] for r in recs)),
        "split_dist": dict(Counter(r["split"] for r in recs)),
        "has_audio": False,
        "has_speaker_id": False,
        "caveat": ("无 speaker ID：speaker 字段为逐条独立占位，无法保证 subject-disjoint；"
                   "结果仅用于管线联调，不可作为论文数字。"),
        "seed": args.seed,
        "val_frac": args.val_frac,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"写出 {len(recs)} 条 -> {out}")
    print("  label 分布:", dict(Counter(r["label"] for r in recs)))
    print("  split 分布:", dict(Counter(r["split"] for r in recs)))
    if skipped:
        print(f"  跳过 {skipped} 条（无文本或标签未知）")
    print(f"  ⚠️ {manifest['caveat']}")
    print(f"  下一步：python -m src.exp0_baseline.train_text --dataset {args.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="导入纯转录数据为项目 JSONL")
    ap.add_argument("--src", required=True, help="原始文件（JSON 数组或 JSONL）")
    ap.add_argument("--name", required=True, help="输出数据集名（data/processed/<name>/）")
    ap.add_argument("--prefix", default="pub_", help="sample_id 前缀")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--label-map", default=None,
                    help='覆盖标签映射，如 \'{"mci": 1}\'')
    main(ap.parse_args())
