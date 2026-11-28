#!/usr/bin/env bash
# 在集群 tmux 里跑 Exp0（不占终端）
# 用法：bash scripts/run_exp0_tmux.sh
set -euo pipefail
SESSION="exp0"

tmux new-session -d -s "$SESSION" 2>/dev/null || true
tmux send-keys -t "$SESSION" "source /work/2026/guotianhang/miniconda3/etc/profile.d/conda.sh && conda activate Pytorch_for_LDBH" C-m
tmux send-keys -t "$SESSION" "cd /work/2026/guotianhang/cognitive_decline_aug" C-m
tmux send-keys -t "$SESSION" "python -m src.exp0_baseline.train_text 2>&1 | tee outputs/exp0/train_text.log" C-m
tmux send-keys -t "$SESSION" "python -m src.exp0_baseline.train_audio 2>&1 | tee outputs/exp0/train_audio.log" C-m

echo "已在 tmux 会话 $SESSION 启动。查看：tmux attach -t $SESSION"
echo "GPU 监控：nvi 或 nvitop"
