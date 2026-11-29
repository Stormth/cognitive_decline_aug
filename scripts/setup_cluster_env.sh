#!/usr/bin/env bash
# 集群环境补充安装：在已有 Pytorch_for_LDBH 环境上装项目依赖
# 用法：bash scripts/setup_cluster_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "[1/4] 加载集群环境（conda + PYTHONNOUSERSITE + HF 镜像）"
# shellcheck disable=SC1091
source scripts/cluster_env.sh

echo "[2/4] 安装依赖（清华源）"
# torchaudio 单独处理：它和环境里的 torch 有严格二进制绑定，
# 直接装容易把 torch 顶掉，所以用 --no-deps 并容忍失败。
python -m pip install -q --no-input \
  "transformers>=4.44" accelerate "sentence-transformers>=3.0" \
  librosa soundfile tqdm pyyaml \
  -i https://pypi.tuna.tsinghua.edu.cn/simple

if ! python -c "import torchaudio" >/dev/null 2>&1; then
  echo "  torchaudio 缺失，尝试 --no-deps 安装（失败不影响文本轨）"
  python -m pip install -q --no-input --no-deps torchaudio \
    -i https://pypi.tuna.tsinghua.edu.cn/simple 2>/dev/null || true
fi

echo "[3/4] 验证导入（这里验证不通过，后面所有实验都跑不了）"
python - <<'EOF'
import torch, transformers, sentence_transformers
print(f"  torch {torch.__version__}  cuda={torch.cuda.is_available()}  devs={torch.cuda.device_count()}")
print(f"  transformers {transformers.__version__}")
print(f"  sentence-transformers {sentence_transformers.__version__}")
from transformers import AutoTokenizer, AutoModel  # noqa: F401
print("  AutoTokenizer/AutoModel 可用")
try:
    import torchaudio
    print(f"  torchaudio {torchaudio.__version__}")
except Exception as e:
    print(f"  torchaudio 不可用（音频轨需要）：{type(e).__name__}")
EOF

echo "[4/4] 完成。下一步：bash scripts/smoke_test.sh"
