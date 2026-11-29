#!/usr/bin/env bash
# 把集群共享的 AD 数据接到项目 data/raw —— 零拷贝、只读，不复制任何大文件。
#
# 为什么不能直接用共享目录：
#   /work/shared/dataset/AD/ADReSS/ADReSS-IS2020-data/train 是 root:700，别人读不了；
#   但同目录下的 zip 是 777，所以 ADReSS 走"解到自己的 data/raw"，
#   其余数据集直接软链接，省 100+ GB 拷贝。
#
# 用法（集群上，项目根目录）：
#   bash scripts/setup_shared_data.sh
#   bash scripts/setup_shared_data.sh --check     # 只做完整性检查，不动文件
set -euo pipefail

SHARED=${SHARED_AD_ROOT:-/work/shared/dataset/AD}
PROJ=$(cd "$(dirname "$0")/.." && pwd)
RAW="$PROJ/data/raw"
CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

echo "共享数据根: $SHARED"
[ -d "$SHARED" ] || { echo "ERROR: 找不到 $SHARED（不在集群或路径变了）"; exit 1; }

if [ "$CHECK_ONLY" -eq 0 ]; then
  mkdir -p "$RAW"
  command -v unzip >/dev/null || { echo "ERROR: 缺 unzip，先 conda install -y unzip 或找管理员"; exit 1; }

  # 1) ADReSS：从 777 的 zip 解到自己的目录
  adress_dir="$RAW/adress/ADReSS-IS2020-data"
  if [ -d "$adress_dir/train" ]; then
    echo "[skip] ADReSS 已解压"
  else
    mkdir -p "$RAW/adress"
    for z in "$SHARED/ADReSS/ADReSS-IS2020-train.zip" "$SHARED/ADReSS/ADReSS-IS2020-test.zip"; do
      [ -f "$z" ] || { echo "ERROR: 缺 $z"; exit 1; }
      echo "解压 $(basename "$z") ..."
      unzip -q -o "$z" -d "$RAW/adress"
    done
  fi

  # ADReSS 官方标签表（test 集平铺，没有 cc/cd 目录，标签只能从这张表来）
  if [ -f "$RAW/adress/2020Labels.txt" ]; then
    echo "[skip] 2020Labels.txt 已在"
  elif [ -f "$SHARED/ADReSS/2020Labels.txt" ]; then
    cp "$SHARED/ADReSS/2020Labels.txt" "$RAW/adress/" && echo "[copy] 2020Labels.txt"
  else
    echo "[warn] 缺 2020Labels.txt，ADReSS test 集将无标签"
  fi

  # 2) 其余数据集：软链接，零拷贝
  for pair in NCMMSC2021_AD:ncmmsc_ad TAUKADIAL:taukadial ADReSSo:adresso ADReSS-M:adress_m TJU-AD:tjuad; do
    src="$SHARED/${pair%%:*}"; dst="$RAW/${pair##*:}"
    if [ -d "$src" ]; then ln -sfn "$src" "$dst"; echo "[link] $dst -> $src"
    else echo "[skip] 不存在 $src"; fi
  done
fi

# 3) 完整性检查
cnt() { find -L "$1" -name "*.wav" 2>/dev/null | wc -l; }
echo
echo "=== 完整性检查 ==="
echo "ADReSS 整段 wav : $(cnt "$RAW/adress/ADReSS-IS2020-data/train/Full_wave_enhanced_audio") train + $(cnt "$RAW/adress/ADReSS-IS2020-data/test/Full_wave_enhanced_audio") test   (期望 108 + 48)"
for c in HC MCI AD; do
  printf "NCMMSC train/%-4s: " "$c"
  ls "$RAW/ncmmsc_ad/AD_dataset_long/train/$c" 2>/dev/null | wc -l
done
echo "NCMMSC test     : $(ls "$RAW/ncmmsc_ad/AD_dataset_long/test_have_label" 2>/dev/null | wc -l)   (期望 119)"
echo "TAUKADIAL wav   : $(cnt "$RAW/taukadial")"
echo "ADReSSo wav     : $(cnt "$RAW/adresso")"
echo "TJU-AD 元数据   : $(wc -l < "$RAW/tjuad/data_process/metadata/ch_metadata_clean.csv" 2>/dev/null || echo 0) 行  (期望 1433 = 1432+表头)"
echo "TJU-AD 转录     : $(wc -l < "$RAW/tjuad/data_process/metadata/ch_metadata_with_transcriptions_cleaned.csv" 2>/dev/null || echo 0) 行"
echo
cat <<'EOF'
下一步：
  python -m src.data.prepare_data    --dataset adress  --raw_dir data/raw/adress
  python -m src.data.prepare_ncmmsc  --raw_dir data/raw/ncmmsc_ad
  python -m src.data.prepare_tjuad   --raw_dir data/raw/tjuad --task all
  python -m src.exp0_baseline.train_text --dataset adress
EOF
