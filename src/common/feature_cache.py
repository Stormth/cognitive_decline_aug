"""特征缓存：数据不拷贝，但**特征要缓存**。

为什么需要：
    音频特征提取一次要 2~3 分钟（345 条 30–60s 录音，wav2vec2）。
    同一数据集换 target（三类/二类/MoCA）、换分类器、换 seed，特征完全一样，
    每跑一次都重新解码等于白烧 GPU。

缓存键包含：数据类型 + 数据集 + 模型名 + 输入指纹
    指纹 = 每条样本的路径/文本 + 文件大小，数据一换自动失效，
    不会出现"改了数据但读到旧特征"的静默错误。

存放：<out_root>/cache/*.npz（已在 .gitignore 的 /outputs/ 下，不进仓库）
"""
import hashlib
import os
from pathlib import Path

import numpy as np


def fingerprint(items):
    """对输入做稳定指纹。items 里可以是字符串、或 (字符串, 大小) 元组。"""
    h = hashlib.sha1()
    for it in items:
        h.update(str(it).encode("utf-8", "ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def audio_items(records):
    """音频指纹：路径 + 文件大小（大小变了说明文件被替换）。"""
    out = []
    for r in records:
        p = r.get("audio_path")
        try:
            size = os.path.getsize(p) if p else -1
        except OSError:
            size = -1
        out.append(f"{p}|{size}")
    return out


def text_items(records, max_length):
    return [f"{(r.get('transcript') or '')[:max_length * 4]}|{max_length}" for r in records]


def cached_matrix(kind, dataset, model, items, compute, out_root=None):
    """有缓存就加载，没有就算一次再存。返回 np.ndarray。"""
    from .config import load_paths

    root = Path(out_root) if out_root else Path(load_paths()["out_root"])
    cache_dir = root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    slug = model.replace("/", "_").replace(":", "_")
    path = cache_dir / f"{kind}_{dataset}_{slug}_{fingerprint(items)}.npz"

    if path.exists():
        try:
            X = np.load(path)["X"]
            if X.shape[0] == len(items):
                print(f"[cache] 命中 {path.name}  shape={X.shape}")
                return X
            print(f"[cache] 形状不符（{X.shape[0]} != {len(items)}），重算")
        except Exception as e:  # 缓存损坏就当没有
            print(f"[cache] 读取失败（{e}），重算")

    X = compute()
    np.savez_compressed(path, X=X)
    print(f"[cache] 已写入 {path.name}  shape={np.asarray(X).shape}")
    return X
