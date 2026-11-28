#!/usr/bin/env bash
# 集群环境补充安装：在已有 Pytorch_for_LDBH 环境上装项目依赖
# 用法：ssh 到计算节点后 `bash scripts/setup_cluster_env.sh`
set -euo pipefail

source /work/2026/guotianhang/miniconda3/etc/profile.d/conda.sh
conda activate Pytorch_for_LDBH

echo "[1/3] 确认缓存目录指向自己（避免 CondaToSPermissionError）"
mkdir -p /work/2026/guotianhang/.cache /work/2026/guotianhang/.conda/pkgs /work/2026/guotianhang/.conda/envs
export XDG_CACHE_HOME=/work/2026/guotianhang/.cache
export CONDA_PKGS_DIRS=/work/2026/guotianhang/.conda/pkgs
export PIP_CACHE_DIR=/work/2026/guotianhang/.cache/pip

echo "[2/3] 安装项目依赖（清华源）"
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "[3/3] 验证 GPU"
python -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPU可用:', torch.cuda.is_available())"

echo "完成。下一步：bash scripts/smoke_test.sh"
