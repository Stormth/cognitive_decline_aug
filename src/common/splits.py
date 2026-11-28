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
