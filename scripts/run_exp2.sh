#!/bin/bash
# 音频轴一条龙：验证 → 增广 → 下游 CV
# 用法：bash scripts/run_exp2.sh [dataset] [transform]
set -u
DS=${1:-adress}
TR=${2:-pause_trim:0.3}
cd "$(dirname "$0")/.." || exit 1
export PYTHONNOUSERSITE=1
PY=${PY:-python}

echo "===== 1. 合成信号自检 ====="
$PY scripts/selftest_transforms.py || exit 1

echo "===== 2. 真实音频上的轴正交验证 ====="
$PY -u scripts/verify_transforms.py --dataset "$DS" --n 10 \
    --only null_shift:10 pause_extend:0.3 pause_trim:0.3

echo "===== 3. 生成增广副本（只用官方 train）====="
OUT=outputs/exp2/aug_${TR//:/_}
$PY -u -m src.exp2_speech_aug.augment --dataset "$DS" \
    --transform "$TR" --out-dir "$OUT"

echo "===== 4. 下游 CV（none / dup / aug）====="
$PY -u scripts/ablate_cv_audio.py --dataset "$DS" --target binary \
    --aug "$OUT/augmented.jsonl" --factors 1.0 1.5 2.0
