"""配置加载：解析 configs/paths.yaml，按 active 键选择路径。

数据纪律：真实数据只放集群 /work。
- load_paths() 的 data_root 永远强制取自 cluster 配置块，
  即使 active=local（本机 dry-run）也不会指向本地数据目录。
- local 配置块刻意不提供 data_root；dry-run 的数据在内存中生成
  （见 common.io.make_toy_records），不落盘、不读写任何真实数据。
"""
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve(p):
    """相对路径按仓库根解析；绝对路径（含 POSIX 的 /work/...）原样返回。

    这样同一份配置在 Windows 本机与 Linux 集群都能用，不会出现
    "C:/Users/..." 这种路径被 Linux 当成相对目录建出来的问题。
    """
    s = str(p)
    # 先用原始字符串判断：Windows 上 Path("/work/x") 会退化成 "\work\x"，
    # 若先转 Path 就再也认不出这是 POSIX 绝对路径了
    if s.startswith("/") or s.startswith("~"):
        return Path(p)
    p = Path(p)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def load_paths(which=None):
    """返回项目路径。data_root 恒为集群路径，不受 active/local 影响。"""
    cfg = load_yaml(PROJECT_ROOT / "configs" / "paths.yaml")
    key = which or cfg["active"]
    block = cfg[key]
    data_root = _resolve(cfg["cluster"]["data_root"])  # 强制：真实数据只在集群
    return {
        "project_root": _resolve(block["project_root"]),
        "data_root": data_root,
        "out_root": _resolve(block["out_root"]),
        "datasets": cfg["datasets"],
        "sources": cfg.get("sources", {}),
    }


def load_exp(name):
    """load_exp('exp0_baseline') -> dict"""
    return load_yaml(PROJECT_ROOT / "configs" / f"{name}.yaml")


def ensure_dirs(paths):
    """只创建输出目录；data_root 由集群数据准备流程创建，本机不碰。"""
    paths["out_root"].mkdir(parents=True, exist_ok=True)
    return paths
