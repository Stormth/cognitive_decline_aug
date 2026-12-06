"""ADReSSo 2021 diagnosis 预处理：原始解包目录 -> 项目统一的 all.jsonl + official_split.jsonl。

为什么需要这一步：`data/raw/adresso/ADReSSo21` 是挑战赛的原始布局
（audio/{ad,cn}/*.wav + 若干 csv），而项目里所有代码都只认
`data/processed/<dataset>/all.jsonl` 这一种 schema。字段与 ADReSS 完全一致，
这样 DECT / Rashidi 这些用 ADReSSo 的工作才能和 ADReSS 上的结论并列比较。

数据事实（2026-12-06 实测）：
- train: 166 条（cn 79 / ad 87），音频在 `diagnosis/train/audio/{cn,ad}/<uid>.wav`
- train 转录: `diagnosis/train/text_transcriptions.csv`，列 uid,diagno,transcription,transcription_pause,probablities
- train MMSE: `diagnosis/train/adresso-train-mmse-scores.csv`，只覆盖 149 人（10 折 CV 的那部分），其余置 None
- test: 71 条，音频 `diagnosis/test-dist/audio/<uid>.wav`，
  转录 `diagnosis/test-dist/text_transcriptions.csv`，**官方标签** `test_results_task1.csv`（Control / ProbableAD）

标签映射：cn/Control -> 0，ad/ProbableAD -> 1。

用法：
    python scripts/prepare_adresso.py --dry-run          # 只看统计，不写文件
    python scripts/prepare_adresso.py                     # 写到 data/processed/adresso/
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_paths

LABEL = {"cn": 0, "control": 0, "ad": 1, "probablead": 1, "probable_ad": 1}


def _read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _norm_label(raw):
    key = (raw or "").strip().lower().replace(" ", "")
    if key not in LABEL:
        raise ValueError(f"未识别的标签 {raw!r}")
    return LABEL[key]


def build(root):
    root = Path(root)
    train_dir = root / "diagnosis" / "train"
    test_dir = root / "diagnosis" / "test-dist"
    rows, problems = [], []

    # ---- train
    tr_text = {r["uid"]: r for r in _read_csv(train_dir / "text_transcriptions.csv")}
    mmse_path = train_dir / "adresso-train-mmse-scores.csv"
    mmse = {}
    if mmse_path.exists():
        for r in _read_csv(mmse_path):
            key = (r.get("adressfname") or r.get("uid") or "").strip()
            val = (r.get("mmse") or "").strip()
            if key and val:
                try:
                    mmse[key] = float(val)
                except ValueError:
                    pass

    for uid, r in sorted(tr_text.items()):
        diag = (r.get("diagno") or "").strip()
        if diag not in ("ad", "cn"):
            problems.append(f"train {uid}: 未知 diagno={diag!r}")
            continue
        wav = train_dir / "audio" / diag / f"{uid}.wav"
        if not wav.exists():
            problems.append(f"train {uid}: 缺音频 {wav}")
            continue
        text = (r.get("transcription") or "").strip()
        rows.append({
            "sample_id": uid,
            "speaker": uid,                 # ADReSSo 一人一段，speaker 与 sample 同名
            "label": _norm_label(diag),
            "transcript": text,
            "transcript_pause": (r.get("transcription_pause") or "").strip() or None,
            "audio_path": str(wav),
            "mmse": mmse.get(uid),
            "split": "train",
            "task": "picture_description",
        })

    # ---- test（标签来自 test_results_task1.csv）
    res_path = test_dir / "test_results_task1.csv"
    if res_path.exists():
        gold = {r["ID"]: r["Prediction"] for r in _read_csv(res_path)}
    else:
        gold = {}
        problems.append(f"缺测试标签文件 {res_path}")
    te_text = {r["uid"]: r for r in _read_csv(test_dir / "text_transcriptions.csv")}

    for uid, r in sorted(te_text.items()):
        wav = test_dir / "audio" / f"{uid}.wav"
        if not wav.exists():
            problems.append(f"test {uid}: 缺音频 {wav}")
            continue
        if uid not in gold:
            problems.append(f"test {uid}: 无官方标签，跳过")
            continue
        rows.append({
            "sample_id": uid,
            "speaker": uid,
            "label": _norm_label(gold[uid]),
            "transcript": (r.get("transcription") or "").strip(),
            "transcript_pause": (r.get("transcription_pause") or "").strip() or None,
            "audio_path": str(wav),
            "mmse": None,
            "split": "test",
            "task": "picture_description",
        })
    return rows, problems


def main(args):
    rows, problems = build(args.root)
    by_split = Counter(r["split"] for r in rows)
    by_label = Counter((r["split"], r["label"]) for r in rows)
    n_txt = sum(1 for r in rows if r["transcript"])
    n_mmse = sum(1 for r in rows if r["mmse"] is not None)

    print(f"[ADReSSo] 共 {len(rows)} 条")
    for sp in ("train", "test"):
        print(f"  {sp:5} n={by_split.get(sp, 0):4d}  "
              f"cn/Control={by_label.get((sp, 0), 0):4d}  ad/AD={by_label.get((sp, 1), 0):4d}")
    print(f"  有转录 {n_txt}/{len(rows)}，有 MMSE {n_mmse}/{len(rows)}")
    if problems:
        print(f"  ⚠ 问题 {len(problems)} 条：")
        for p in problems[:8]:
            print("   -", p)
    if rows:
        r = rows[0]
        print("  样例:", r["sample_id"], "label", r["label"], "|", r["transcript"][:90])

    if args.dry_run:
        print("[dry-run] 未写文件")
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "all.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "official_split.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"sample_id": r["sample_id"], "split": r["split"]},
                               ensure_ascii=False) + "\n")
    print(f"[out] {out/'all.jsonl'}  与  {out/'official_split.jsonl'}")
    if problems:
        (out / "problems.txt").write_text("\n".join(problems), encoding="utf-8")
        print(f"[out] 问题清单 -> {out/'problems.txt'}")


if __name__ == "__main__":
    paths = load_paths()
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/adresso/ADReSSo21")
    ap.add_argument("--out", default=str(Path(paths["data_root"]) / "processed" / "adresso"))
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
