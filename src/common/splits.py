"""Subject-disjoint 划分：同一说话人的所有样本只能落在一个 split。

对应备忘的评测协议：防 speaker 泄漏；倍数只在验证集上选，测试集只评估一次。
"""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def subject_disjoint_indices(speakers, val_frac=0.2, seed=42):
    """返回 subject-disjoint 的 (train_idx, val_idx) 索引。

    特征提取很贵，多种子实验应先提一次全量特征，再用本函数切索引。
    """
    speakers = np.asarray(speakers)
    idx = np.arange(len(speakers))
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    return next(splitter.split(idx, groups=speakers))


def subject_disjoint_split(records, speaker_col="speaker", val_frac=0.2, seed=42):
    """records: list[dict]。返回 (train_records, val_records)。"""
    speakers = np.array([r[speaker_col] for r in records])
    tr_idx, va_idx = subject_disjoint_indices(speakers, val_frac, seed)
    return [records[i] for i in tr_idx], [records[i] for i in va_idx]


def load_official_split(path):
    """加载官方划分文件（CSV/JSONL），需含 sample_id 与 split 列。"""
    if path is None:
        return None
    import pandas as pd
    if str(path).endswith(".jsonl"):
        df = pd.read_json(path, lines=True)
    else:
        df = pd.read_csv(path)
    return dict(zip(df["sample_id"], df["split"]))


def apply_official_split(records, mapping):
    """按官方划分把 records 分成 train/val/test。"""
    if mapping is None:
        return None
    out = {"train": [], "val": [], "test": []}
    for r in records:
        s = mapping.get(r.get("sample_id"))
        if s in out:
            out[s].append(r)
    return out


def assert_no_speaker_leak(train, val, speaker_col="speaker"):
    tr = {r[speaker_col] for r in train}
    va = {r[speaker_col] for r in val}
    overlap = tr & va
    if overlap:
        raise ValueError(f" speaker 泄漏！{len(overlap)} 个说话人同时出现在 train/val")
    return True


def resolve_official(cfg, cli_path, recs, dataset=None, data_root=None):
    """解析官方划分，返回 (train_idx, eval_idx, eval_name) 或 None。

    cli_path 传 "auto" 表示用 <data_root>/processed/<dataset>/official_split.jsonl。
    有官方划分时 seed 循环没有意义（划分固定），调用方应只评一次。
    """
    from pathlib import Path

    spec = cli_path or cfg.get("split", {}).get("official_split")
    if not spec:
        return None
    if str(spec).lower() == "auto":
        if data_root is None:
            from .config import load_paths
            data_root = load_paths()["data_root"]
        spec = Path(data_root) / "processed" / (dataset or cfg.get("dataset")) / "official_split.jsonl"
    p = Path(spec)
    if not p.exists():
        print(f"[warn] 官方划分文件不存在：{p}，退回按 seed 的 subject-disjoint 划分")
        return None
    parts = apply_official_split(recs, load_official_split(p))
    ids = {r["sample_id"]: i for i, r in enumerate(recs)}
    if not parts["train"]:
        return None
    ev_name = "test" if parts["test"] else "val"
    ev = parts["test"] or parts["val"]
    if not ev:
        print("[warn] 官方划分里没有 test/val，退回 seed 划分")
        return None
    return ([ids[r["sample_id"]] for r in parts["train"]],
            [ids[r["sample_id"]] for r in ev], ev_name)
