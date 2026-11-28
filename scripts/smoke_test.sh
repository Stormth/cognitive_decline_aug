#!/usr/bin/env bash
# 链路自检：dry-run 跑通所有脚本（不需要真实数据和模型权重）
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Exp0 文本基线 ==="
python -m src.exp0_baseline.train_text --dry-run

echo "=== Exp0 音频基线 ==="
python -m src.exp0_baseline.train_audio --dry-run

echo "=== Exp1 文本增广：生成 ==="
python -m src.exp1_text_aug.generate --dry-run

echo "=== Exp1 文本增广：过滤 ==="
python -m src.exp1_text_aug.filter --dry-run

echo "=== Exp1 文本增广：评估（倍数扫描+McNemar）==="
python -m src.exp1_text_aug.evaluate --dry-run

echo "全部通过。"
