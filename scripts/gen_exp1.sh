#!/usr/bin/env bash
# 在 GPU 节点上跑 Exp1 生成（Qwen3.6 27B）。
#
# 用法（在 node03/04 上）：
#   bash scripts/gen_exp1.sh                      # 默认 50/类
#   LIMIT=10 BATCH=4 bash scripts/gen_exp1.sh     # 小批量打样
#   DATASET=tjuad_2_1 TARGET=moca bash scripts/gen_exp1.sh
#
# 为什么单独一支脚本：
# 1. 生成要 transformers 5.24 + 无 torchvision 冲突 → 用 venvs/gen（基于 rl-algo）
# 2. 模型 54G，需要 4 张卡；CUDA_VISIBLE_DEVICES 必须在这里定，避免占用登录节点
# 3. pip 默认源在集群不通，装依赖要加 -i https://pypi.tuna.tsinghua.edu.cn/simple
set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONNOUSERSITE=1
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/work/2026/guotianhang/.cache/huggingface
export TOKENIZERS_PARALLELISM=false

PY="${PY:-/work/2026/guotianhang/venvs/gen/bin/python}"
LIMIT="${LIMIT:-50}"
BATCH="${BATCH:-4}"
CHUNK="${CHUNK:-20}"
DATASET="${DATASET:-tjuad_2_1}"
TARGET="${TARGET:-moca}"
GPUS="${GPUS:-0,1,2,3}"

if [ ! -x "$PY" ]; then
  echo "找不到生成环境 $PY" >&2
  echo "建环境：python -m venv --system-site-packages <venv> 后 pip install -i 清华源 fla-core einops scikit-learn pandas" >&2
  exit 1
fi

mkdir -p logs
LOG="logs/gen_${DATASET}_${TARGET}_${LIMIT}.log"

CUDA_VISIBLE_DEVICES="$GPUS" "$PY" -u -m src.exp1_text_aug.generate \
  --dataset "$DATASET" --target-scheme "$TARGET" \
  --limit-per-target-class "$LIMIT" --batch-size "$BATCH" --chunk "$CHUNK" \
  2>&1 | tee "$LOG"

echo "日志：$LOG"
echo "产物：outputs/exp1/generated_${DATASET}_${TARGET}.jsonl"
