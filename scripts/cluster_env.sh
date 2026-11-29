#!/usr/bin/env bash
# 集群统一环境：被 setup_cluster_env.sh / run_*.sh 等 source
#
# 关键作用（这三个坑都是实测踩过的）：
#   1. PYTHONNOUSERSITE=1  必须！~/.local 下有另一套 torch/torchvision，
#      会遮住 conda 环境的 torch，报 "operator torchvision::nms does not exist"
#   2. HF_ENDPOINT        huggingface.co 在集群被墙，只能走 hf-mirror
#   3. HF_HOME            把模型缓存放到 /work（家目录配额小，且要跨节点共享）

CONDA_ROOT="${CONDA_ROOT:-/work/2026/guotianhang/miniconda3}"
CONDA_ENV="${CONDA_ENV:-Pytorch_for_LDBH}"

if [ ! -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]; then
  echo "错误：找不到 $CONDA_ROOT/etc/profile.d/conda.sh" >&2
  echo "  请确认 conda 安装位置，或用 CONDA_ROOT=/path/to/miniconda3 覆盖" >&2
  return 1 2>/dev/null || exit 1
fi

# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"

# 该集群的 env 建在 $CONDA_ROOT/../.conda/envs 下，不在 conda 默认扫描路径里，
# 按名字 activate 会报 EnvironmentNameNotFound，所以优先按绝对路径激活。
ENV_DIR_CANDIDATES="
$CONDA_ROOT/envs/$CONDA_ENV
/work/2026/guotianhang/.conda/envs/$CONDA_ENV
$HOME/.conda/envs/$CONDA_ENV
"
ENV_DIR=""
for d in $ENV_DIR_CANDIDATES; do
  if [ -d "$d" ]; then ENV_DIR="$d"; break; fi
done

if [ -n "$ENV_DIR" ]; then
  conda activate "$ENV_DIR"
else
  echo "[env] 未找到环境目录，尝试按名字激活 $CONDA_ENV" >&2
  conda activate "$CONDA_ENV"
fi

# 屏蔽用户级 site-packages：否则 ~/.local 的 torchvision 与环境的 torch 版本不匹配
export PYTHONNOUSERSITE=1

# 模型下载与缓存
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-/work/2026/guotianhang/.cache/huggingface}"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/work/2026/guotianhang/.cache/pip}"
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" 2>/dev/null || true

echo "[env] python=$(command -v python)"
echo "[env] HF_ENDPOINT=$HF_ENDPOINT  HF_HOME=$HF_HOME"
