#!/usr/bin/env bash
# 在集群 tmux 里跑 Exp0（不占终端）
# 用法：bash scripts/run_exp0_tmux.sh [dataset]
#   例：bash scripts/run_exp0_tmux.sh pitt_public
set -euo pipefail
cd "$(dirname "$0")/.."
SESSION="exp0"
DATASET="${1:-}"
DATASET_ARG=""
[ -n "$DATASET" ] && DATASET_ARG="--dataset $DATASET"

mkdir -p outputs/exp0
tmux new-session -d -s "$SESSION" 2>/dev/null || true
# 统一环境（conda + PYTHONNOUSERSITE + HF 镜像）都在 cluster_env.sh 里
tmux send-keys -t "$SESSION" "cd $(pwd) && source scripts/cluster_env.sh" C-m
tmux send-keys -t "$SESSION" "python -m src.exp0_baseline.train_text $DATASET_ARG 2>&1 | tee outputs/exp0/train_text.log" C-m
tmux send-keys -t "$SESSION" "python -m src.exp0_baseline.train_audio $DATASET_ARG 2>&1 | tee outputs/exp0/train_audio.log" C-m

echo "已在 tmux 会话 $SESSION 启动。查看：tmux attach -t $SESSION"
echo "GPU 监控：nvi 或 nvitop"
