#!/bin/bash
# Exp1 文本轨一条龙：LSLP 生成 -> 池化/QC -> 对照池 -> BioBERT 四臂
#
# 用法：bash scripts/run_exp1_dect.sh adresso        # ADReSSo 官方 166/71
#       bash scripts/run_exp1_dect.sh adress         # ADReSS  官方 108/48
#
# 两段环境不一样（集群的硬约束，别合并）：
#   1) 生成：必须用 gen venv（torch 2.15 + transformers 5.24），需 3-4 张 GPU、约 1 小时
#   2) 训练/评估：用 Pytorch_for_LDBH（需 sentencepiece；tokenizer 见 README C50）
set -u
DS=${1:-adresso}
cd "$(dirname "$0")/.." || exit 1
export PYTHONNOUSERSITE=1
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/work/2026/guotianhang/.cache/huggingface
GEN_PY=/work/2026/guotianhang/venvs/gen/bin/python
EVAL_PY=/work/2026/guotianhang/.conda/envs/Pytorch_for_LDBH/bin/python
OUT=outputs/exp1
mkdir -p logs "$OUT"

echo "===== 1. LSLP 生成（label_preserved + label_switched）====="
if [ -f "$OUT/generated_${DS}_lslp_label.jsonl" ]; then
  echo "  已存在，跳过（要重跑就删掉该文件）"
else
  CUDA_VISIBLE_DEVICES=0,1,2,3 $GEN_PY -u -m src.exp1_text_aug.generate \
    --dataset "$DS" --target-scheme label --lang en \
    --modes label_preserved label_switched \
    --marker-retry 0 --batch-size 6 --chunk 20 --tag lslp \
    2>&1 | tee "logs/lslp_${DS}.log" | tail -5
fi

echo "===== 2. 池化 + QC（丢中文污染/过短）====="
$EVAL_PY -u scripts/build_lslp_pools.py \
  --gen "$OUT/generated_${DS}_lslp_label.jsonl" --out-dir "$OUT/$DS"

echo "===== 3. 对照池（复制 / 乱序，与保持池等长）====="
$EVAL_PY -u scripts/build_controls.py --dataset "$DS" \
  --pool "$OUT/$DS/lslp_preserved.jsonl" --out-dir "$OUT/$DS"

echo "===== 4. BioBERT 四臂（各 8 seeds）====="
for pool in none ctrl_dup ctrl_shuffle lslp_preserved; do
  extra=""
  [ "$pool" != "none" ] && extra="--aug $OUT/$DS/$pool.jsonl"
  echo "----- $pool -----"
  $EVAL_PY -u scripts/finetune_text.py --dataset "$DS" --model biobert \
    --seeds 8 --epochs 5 --lr 2e-5 $extra 2>&1 | grep -E "^\[|seed=" | tail -10
done
echo "完成。对照结论判据见 README §5（12-10 那条）"
