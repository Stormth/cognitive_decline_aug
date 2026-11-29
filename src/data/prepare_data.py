"""原始数据 -> 项目统一 JSONL（复现第一步）。

支持两种官方数据（都在集群 /work 上处理，脚本本身可从本地同步）：

  ADReSS 2020   : 有人工 CHAT(.cha) 转录；train 108 / test 48；CSV 含 AD/CN 标签与 MMSE
  ADReSSo 2021  : 只有音频；train 166 / test 71；CSV 含 AD/CN 标签；转录需 ASR(Whisper)

输出（写到 cluster.data_root/processed/<dataset>/）：
  all.jsonl           每条: sample_id/speaker/label/transcript/audio_path/split/mmse
  official_split.jsonl sample_id -> split（train/val/test），供 subject-disjoint + 官方划分

用法（在集群上）：
  python -m src.data.prepare_data --dataset adress --raw_dir /work/.../data/raw/adress
  python -m src.data.prepare_data --dataset adresso --raw_dir /work/.../data/raw/adresso --asr whisper-1
  python -m src.data.prepare_data --dataset adress --raw_dir ... --dry-run   # toy 验证链路

设计原则：
- speaker 从文件名自适应抽取（ADReSS 常见 <ID>_<age>_<gender>.wav，取首段 ID）
- 官方 train/test 划分保留，val 从 train 按 subject-disjoint 切（避免测试集泄漏）
- ASR 惰性导入：没装 whisper 时给出清晰提示；dry-run 不需要
"""
import argparse
import json
import re
from pathlib import Path

from ..common.config import load_paths
from ..common.io import write_jsonl

# ---------- CHAT 转录解析（ADReSS 人工转录） ----------

def parse_cha(text, keep_disfluency=True):
    """解析 CHAT(.cha) 文件，只取参与者(PAR)话语，转成干净转录。

    CHAT 标注处理（参考 jheitz/coling2025 chat_parser 与 talkbank 规范）：
      *PAR:  ...   参与者话语（保留）
      *INV:  ...   访谈者（丢弃）
      &um / &uh     填充词 -> um / uh（保留为 marker）
      xxx           听不清 -> 丢弃
      [x 3]         重复 -> 展开为前面词 x3
      [//]          修订 -> 保留最终版本（丢弃标记前的修订内容）
      (.) (..) (...) 停顿 -> <pause>（短/中/长统一，可细分）
      %mor: ...     形态标注行（丢弃）
      @ 开头        文件头（丢弃）
    """
    lines = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line or line.startswith("%") or line.startswith("@"):
            continue
        if line.startswith("*PAR:"):
            lines.append(line[len("*PAR:"):].strip())
        # *INV: 等其它说话人一律丢弃
    joined = " ".join(lines)
    # 清理字面 \t（有些转录导出为反斜杠+t 而非真制表符）
    joined = joined.replace("\\t", " ").strip()

    # 修订 [//]：丢弃标记前的修订内容，保留其后最终版本
    #   "is [//] he's" -> "he's"
    joined = re.sub(r"\S+\s*\[//\]\s*", "", joined)
    # 重复 [x N]：展开前面一个词
    def expand_repeat(m):
        word = m.group(1).strip()
        n = int(m.group(2))
        return " " + " ".join([word] * (n + 1))  # 原词 + 重复 n 次
    joined = re.sub(r"([^\s\[]+)\s*\[x\s*(\d+)\]", expand_repeat, joined)
    # 停顿标记
    joined = re.sub(r"\(\.\.\.\)|\(\.\.\)|\(\.\)", " <pause> ", joined)
    # 填充词
    joined = re.sub(r"&-(um|uh|erm|er)\b", r"\1", joined, flags=re.I)
    joined = re.sub(r"&(um|uh|erm|er)\b", r"\1", joined, flags=re.I)
    # 听不清 / 其它方括号标注
    joined = re.sub(r"\bxxx\b", "", joined, flags=re.I)
    joined = re.sub(r"\[[^\]]*\]", "", joined)
    # 清理空白
    joined = re.sub(r"\s+", " ", joined).strip()
    if not keep_disfluency:
        joined = re.sub(r"\b(um|uh|erm|er)\b", "", joined, flags=re.I)
        joined = joined.replace("<pause>", " ")
        joined = re.sub(r"\s+", " ", joined).strip()
    return joined


# ---------- 标签 / 说话人解析 ----------

def _read_label_map(raw_dir):
    """从常见 CSV 读取 sample_id -> (label, split, mmse)。兼容不同列名。"""
    import csv
    cands = []
    for p in raw_dir.rglob("*.csv"):
        cands.append(p)
    if not cands:
        return {}
    label_map = {}
    for csv_path in cands:
        with open(csv_path, "r", encoding="utf-8-sig", errors="ignore") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                continue
            cols = {c.lower().strip(): c for c in reader.fieldnames}
            id_col = next((cols[k] for k in ("file_id", "filename", "file", "sample_id", "id", "name")
                           if k in cols), None)
            lab_col = next((cols[k] for k in ("label", "diagnosis", "class", "condition", "group")
                            if k in cols), None)
            split_col = next((cols[k] for k in ("split", "set", "partition") if k in cols), None)
            mmse_col = next((cols[k] for k in ("mmse", "mmse_total") if k in cols), None)
            if not id_col or not lab_col:
                continue
            for row in reader:
                sid = str(row[id_col]).strip()
                lab = str(row[lab_col]).strip().lower()
                label = 1 if lab in ("ad", "alzheimer", "dementia", "1", "adrd", "yes") else 0
                split = str(row[split_col]).strip().lower() if split_col else None
                if split not in ("train", "val", "test"):
                    split = None
                mmse = None
                if mmse_col and row[mmse_col]:
                    try:
                        mmse = float(row[mmse_col])
                    except ValueError:
                        mmse = None
                label_map[Path(sid).stem] = {"label": label, "split": split, "mmse": mmse}
    return label_map


def _read_adress_labels(raw_dir):
    """读 ADReSS 官方 2020Labels.txt（`ID ; age; gender;Label ;mmse`，分号分隔）。

    Why 必须有它：ADReSS 的 test 音频是平铺的（S160.wav…），没有 cc/cd 目录，
    光靠路径推不出标签，会把整个 test 集判成 HC。
    """
    import csv
    out = {}
    cands = list(Path(raw_dir).rglob("*Labels.txt")) + list(Path(raw_dir).rglob("*labels.txt"))
    for p in cands:
        with open(p, "r", encoding="utf-8-sig", errors="ignore") as f:
            rows = [line.rstrip("\n") for line in f if line.strip()]
        if not rows:
            continue
        for line in rows[1:]:  # 跳过表头
            parts = [x.strip() for x in line.split(";")]
            if len(parts) < 4:
                continue
            sid = Path(parts[0]).stem
            try:
                label = int(float(parts[3]))
            except ValueError:
                continue
            mmse = None
            if len(parts) >= 5 and parts[4]:
                try:
                    mmse = float(parts[4])
                except ValueError:
                    mmse = None
            out[sid] = {"label": label, "mmse": mmse}
    if out:
        print(f"[info] 读到 ADReSS 官方标签 {len(out)} 条（含 test 集 MMSE）")
    return out


def _infer_label_from_path(path):
    """从路径中的目录名推断标签（兜底）。"""
    s = str(path).lower()
    # ADReSS 官方目录名：cc = control, cd = dementia。先判，避免被后面的规则抢走
    seg = re.split(r"[\\/]+", s)
    if "cd" in seg:
        return 1
    if "cc" in seg:
        return 0
    if re.search(r"(^|[/\\])ad([/\\]|$)|_ad\b|\bad_", s):
        return 1
    if re.search(r"(^|[/\\])cn([/\\]|$)|_cn\b|\bcn_|control|healthy|hc", s):
        return 0
    return None


def _infer_split_from_path(path, raw_dir):
    """从路径中的 train/test 目录名推断划分（兜底）。"""
    rel = Path(path).relative_to(raw_dir)
    parts = [p.lower() for p in rel.parts]
    for p in parts:
        if p in ("train", "training"):
            return "train"
        if p in ("test", "testing"):
            return "test"
        if p in ("dev", "val", "validation", "devset"):
            return "val"
    return None


def _speaker_from_stem(stem):
    """从文件名抽 speaker ID。ADReSS 常见 <ID>_<age>_<gender> -> 取首段。"""
    # 去掉常见扩展缀
    parts = re.split(r"[_\-]", stem)
    if len(parts) >= 2 and re.fullmatch(r"\d+", parts[0]):
        return parts[0]
    return parts[0] if parts else stem


def _find_transcript(audio_path, raw_dir, cache):
    """按同名/同 ID 查找 .cha 或 .txt 转录。"""
    stem = audio_path.stem
    if stem in cache:
        return cache[stem]
    found = None
    for ext in (".cha", ".CHAT", ".txt", ".text"):
        for p in raw_dir.rglob("*" + ext):
            if p.stem == stem or p.stem.startswith(stem):
                found = p
                break
        if found:
            break
    cache[stem] = found
    return found


# ---------- 主流程 ----------

def _transcribe_with_whisper(paths, model_name, device="cuda"):
    """用 Whisper 生成转录（ADReSSo 必需）。惰性导入。"""
    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
    except ImportError as e:
        raise RuntimeError("ADReSSo 需要 ASR。请先安装 transformers/torch 或用 --transcript_dir 提供现成转录。") from e
    model_id = "openai/whisper-large-v3" if model_name in ("whisper-1", "large-v3", None) else model_name
    dtype = torch.float16 if torch.cuda.is_available() and device == "cuda" else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True)
    model.to(device)
    proc = AutoProcessor.from_pretrained(model_id)
    pipe = pipeline("automatic-speech-recognition", model=model, tokenizer=proc.tokenizer,
                    feature_extractor=proc.feature_extractor, device=device,
                    torch_dtype=dtype, chunk_length_s=30, batch_size=8)
    return pipe, model_id


def main(args):
    paths = load_paths("local" if args.dry_run else None)  # dry-run 输出落本地
    raw_dir = Path(args.raw_dir)
    if args.dry_run:
        # toy：构造 6 条记录验证写盘与字段，不读真实数据
        from ..common.io import make_toy_records
        recs = make_toy_records(n=6, seed=42)
        for i, r in enumerate(recs):
            r["split"] = "train" if i < 4 else "test"
            r["mmse"] = None
        out = paths["out_root"] / "prepared_toy"
        write_jsonl(recs, out / "all.jsonl")
        write_jsonl([{"sample_id": r["sample_id"], "split": r["split"]} for r in recs],
                    out / "official_split.jsonl")
        print(f"[dry-run] 写出 {len(recs)} 条 toy 记录到 {out}")
        return

    if not raw_dir.exists():
        raise FileNotFoundError(f"raw_dir 不存在（应指向集群上的数据目录）：{raw_dir}")

    label_map = _read_label_map(raw_dir)
    # ADReSS 官方标签优先（test 集平铺、无 cc/cd 目录，只能靠这张表）
    for k, v in _read_adress_labels(raw_dir).items():
        label_map.setdefault(k, {}).update({kk: vv for kk, vv in v.items() if vv is not None})

    audio_exts = ("*.wav", "*.WAV", "*.flac", "*.mp3")
    audios = sorted({p for ext in audio_exts for p in raw_dir.rglob(ext)})
    # ADReSS 同一目录下既有整段音频（Full_wave_enhanced_audio）又有切片
    # （Normalised_audio-chunks），只保留整段，否则一条样本会被拆成几十条
    n_before = len(audios)
    audios = [p for p in audios if "Normalised_audio-chunks" not in p.parts]
    if n_before != len(audios):
        print(f"[info] 跳过 {n_before - len(audios)} 个切片音频（Normalised_audio-chunks），保留整段 {len(audios)} 条")
    if not audios:
        raise RuntimeError(f"在 {raw_dir} 下未找到音频文件，请检查 --raw_dir")

    transcript_cache = {}
    asr_pipe = None
    records = []
    for ap in audios:
        stem = ap.stem
        meta = label_map.get(stem, {})
        label = meta.get("label")
        if label is None:
            label = _infer_label_from_path(ap)
        if label is None and args.dataset.lower() in ("adress", "adress2020"):
            label = 1 if stem.upper().startswith("AD") else 0
        if label is None:
            print(f"[warn] 无法推断标签，跳过 {ap}")
            continue

        split = meta.get("split") or _infer_split_from_path(ap, raw_dir) or "train"
        speaker = _speaker_from_stem(stem)

        # 转录：优先现成 CHAT/txt；否则若指定 ASR 则生成
        transcript = ""
        tp = _find_transcript(ap, raw_dir, transcript_cache)
        if tp:
            txt = tp.read_text(encoding="utf-8", errors="ignore")
            transcript = parse_cha(txt) if tp.suffix.lower() in (".cha", ".chat") else txt.strip()
        elif args.asr:
            if asr_pipe is None:
                asr_pipe, _ = _transcribe_with_whisper(paths, args.asr, args.device)
            transcript = asr_pipe(str(ap))["text"].strip()
        elif args.dataset.lower().startswith("adresso"):
            print(f"[warn] ADReSSo 无转录且未指定 --asr，{stem} 的 transcript 为空（音频基线仍可用）")

        records.append({
            "sample_id": stem,
            "speaker": speaker,
            "label": label,
            "transcript": transcript,
            "audio_path": str(ap),
            "split": split,
            "mmse": meta.get("mmse"),
        })

    out = paths["data_root"] / "processed" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(records, out / "all.jsonl")
    write_jsonl([{"sample_id": r["sample_id"], "split": r["split"]} for r in records],
                out / "official_split.jsonl")

    from collections import Counter
    print(f"写出 {len(records)} 条 -> {out}")
    print("  split 分布:", dict(Counter(r["split"] for r in records)))
    print("  label 分布:", dict(Counter(r["label"] for r in records)))
    print("  有转录:", sum(1 for r in records if r["transcript"]))
    print("  下一步：确认 configs/paths.yaml datasets 映射，跑 Exp0 基线")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adresso", help="adress / adresso / pitt / 自定义")
    ap.add_argument("--raw_dir", default="", help="集群上原始数据目录（含音频/转录/CSV）")
    ap.add_argument("--asr", default=None, help="ADReSSo 用 ASR 生成转录：whisper-1 或 HF 模型名")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
