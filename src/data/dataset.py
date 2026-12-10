"""数据集加载：期望 JSONL，每条记录含 sample_id/speaker/label/transcript/audio_path。"""
import json
from pathlib import Path

from ..common.config import load_paths
from ..common.io import read_jsonl, make_toy_records
from ..common.splits import subject_disjoint_split, load_official_split, apply_official_split


def load_records(dataset="adresso", split=None, dry_run=False):
    """加载记录。dry_run=True 时生成 toy 数据。"""
    if dry_run:
        return make_toy_records(n=60, seed=42)
    paths = load_paths()
    name = paths["datasets"].get(dataset, dataset)
    base = paths["data_root"] / "processed" / name
    if split:
        p = base / f"{split}.jsonl"
    else:
        p = base / "all.jsonl"
    if not p.exists():
        raise FileNotFoundError(
            f"未找到 {p}。真实数据只在集群 {paths['data_root']} 上加载，"
            "不要把数据复制到本地；本机验证请用 --dry-run。数据准备见 README。"
        )
    recs = read_jsonl(p)
    # 老数据（如 ADReSS）把 audio_path 存成相对仓库根的路径；统一解析成绝对路径，
    # 这样从 worktree / 其他 cwd 运行也能取到音频。
    root = Path(paths["project_root"])
    for r in recs:
        ap = r.get("audio_path")
        if ap and not Path(ap).is_absolute():
            r["audio_path"] = str(root / ap)
    return recs


def build_splits(cfg, dry_run=False):
    """按配置构建 train/val(/test)，保证 subject-disjoint。"""
    records = load_records(cfg["dataset"], dry_run=dry_run)
    sp = cfg["split"]
    official = load_official_split(sp.get("official_split"))
    if official:
        parts = apply_official_split(records, official)
        return parts
    train, val = subject_disjoint_split(
        records,
        speaker_col=cfg.get("speaker_col", "speaker"),
        val_frac=sp.get("val_frac", 0.2),
        seed=sp.get("seed", 42),
    )
    return {"train": train, "val": val}
