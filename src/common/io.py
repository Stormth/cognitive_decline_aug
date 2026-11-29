"""数据读写：统一 JSONL 记录格式，支持 toy 数据生成（--dry-run 用）。"""
import json
import random
from pathlib import Path


def read_jsonl(path):
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


TOY_TEXTS = {
    1: [
        "well the boy is he's taking the cookie you know the the the cookie from the jar",
        "um the man uh he's reaching I think he's reaching for the uh the biscuit",
        "the the woman she is washing the dishes and the boy he is stealing uh stealing a cookie",
    ],
    0: [
        "The boy is reaching into the cookie jar while the man is washing dishes in the sink.",
        "A man and a boy are in the kitchen; the boy is taking a cookie from the jar.",
        "There is a woman cleaning up and a child reaching for some cookies on the table.",
    ],
}


def make_toy_records(n=60, seed=42):
    """生成带 speaker/label/transcript 的 toy 数据，用于 dry-run 验证链路。"""
    rng = random.Random(seed)
    records = []
    for i in range(n):
        label = rng.randint(0, 1)
        speaker = f"spk{i // 3:03d}"
        text = rng.choice(TOY_TEXTS[label])
        records.append({
            "sample_id": f"s{i:04d}",
            "speaker": speaker,
            "label": label,
            "label_bin": label,
            # 造一个与标签同向的 MoCA（正常 26-30，异常 6-25），供回归分支自检
            "moca": float(rng.uniform(26, 30) if label == 0 else rng.uniform(6, 25)),
            "transcript": text,
            "audio_path": None,
        })
    return records
