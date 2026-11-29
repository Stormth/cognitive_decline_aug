#!/usr/bin/env bash
# 链路自检：dry-run 跑通所有脚本（不需要真实数据和模型权重）
set -euo pipefail
cd "$(dirname "$0")/.."

# 集群上自动加载 conda 环境（含 PYTHONNOUSERSITE）；本机无 /work 时跳过
_CONDA_SH="${CONDA_ROOT:-/work/2026/guotianhang/miniconda3}/etc/profile.d/conda.sh"
if [ -f "$_CONDA_SH" ] && [ -f scripts/cluster_env.sh ]; then
  # shellcheck disable=SC1091
  source scripts/cluster_env.sh >/dev/null 2>&1 || true
fi

# 兜底：集群上 ~/.local 有另一套 torch/torchvision，会遮住 conda 环境的 torch
export PYTHONNOUSERSITE=1

# 仓库完整性：防止 .gitignore 误伤源码
# （曾因 ".gitignore" 里的 "data/" 规则把 src/data/ 整个代码包漏在仓库外）
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  ignored_src=$(git ls-files -o -i --exclude-standard -- 'src' | grep -E '\.py$' || true)
  if [ -n "$ignored_src" ]; then
    echo "错误：以下源码被 .gitignore 忽略，不会被提交（会克隆不全）："
    echo "$ignored_src"
    exit 1
  fi
fi

# 路径检查：dry-run 用的 local 输出必须落在仓库内（防止配置写死某台机器的绝对路径）
python - <<'EOF'
from src.common.config import PROJECT_ROOT, load_paths
out = load_paths("local")["out_root"].resolve()
if PROJECT_ROOT.resolve() not in out.parents:
    raise SystemExit(f"错误：local.out_root 不在仓库内 -> {out}")
print(f"[路径检查] out_root = {out}")
EOF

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
