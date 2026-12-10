# 复现手册（照着做即可）

> **环境**：本机 Windows，集群 Linux。**本机只跑代码和 toy 自检，真实数据只在集群。
> 配套：`README.md`（项目说明）、`../认知下降数据增广研究备忘.md`（方法依据）。
>
> **在哪里敲什么**：
> - **本机 Windows**：PowerShell 或 CMD → 只做 Step 0 自检；代码经 GitHub 同步
> - **集群**：SSH 登录后是 Linux shell → Step 2~6 全部在集群终端里敲
>
> 真实数据只在集群 `/work/2026/guotianhang/cognitive_decline_aug/data/`。

复现分 6 步，从拿到数据到跑出 Exp0/Exp1 结果。**先做 Step 0 自检**确认链路通。

---

## Step 0 · 本机自检（Windows，5 分钟，不碰真实数据）

在本机 PowerShell 或文件资源管理器里双击运行：

```powershell
cd C:\Users\gth15\WorkBuddy\2026-11-23-18-37-18\cognitive_decline_aug
.\scripts\smoke_test.bat
```

（CMD 里则是 `scripts\smoke_test.bat`；Git Bash 用户也可 `bash scripts/smoke_test.sh`。）

看到 `ALL PASSED` 即表示 Exp0/Exp1 全链路、多种子、量化指标都正常。
这一步用的是内存里生成的 toy 数据，输出只写本地 `outputs/`，不读写真实数据。

> 提示：本机 Python 用 `python` 命令即可（已验证系统 Python 3.11 装齐了
> numpy/scipy/scikit-learn/pyyaml）。若报"找不到模块"，先
> `python -m pip install numpy scipy scikit-learn pyyaml`。

---

## Step 1 · 连集群 + 拉取代码

### 1.1 连接（按集群指南）

```powershell
ssh -o BatchMode=yes mu01 "echo LOGIN_OK"     # 判断认证状态
ssh guotianhang@mu01                           # 登录跳板，再 ssh 到计算节点
```

若 `Connection closed` → 浏览器打开 `https://frp.dang.group:55310/`
（密码 `cca.cca`）重新认证。院内直连可跳过 frp：mu01 `10.10.17.200`。

### 1.2 在集群上拉取代码（推荐，已建公开仓库）

代码已托管在 GitHub：**https://github.com/Stormth/cognitive_decline_aug**

在集群上执行：

```bash
mkdir -p /work/2026/guotianhang
cd /work/2026/guotianhang
git clone https://github.com/Stormth/cognitive_decline_aug.git
cd cognitive_decline_aug
```

公开仓库，无需认证。后续本机改了代码：本机 `git push`，集群 `git pull` 即可同步。

> 集群若访问 GitHub 慢/失败，可设代理或改用镜像；实在不行再用备选方式：
> 本机 `scp -r cognitive_decline_aug guotianhang@mu01:/work/2026/guotianhang/`
> （**只传代码，数据绝不走 scp**）。
>
> 注意：仓库不含 `data/` 和 `outputs/`（已 gitignore），clone 后这两个目录不存在，
> 属正常——Step 2 会创建 `data/raw`，代码运行时会自动创建 `outputs/`。

### 1.3 集群上装依赖

```bash
cd /work/2026/guotianhang/cognitive_decline_aug
bash scripts/setup_cluster_env.sh     # 加载环境 + 补装依赖 + 验证导入与 GPU
```

所有脚本统一 `source scripts/cluster_env.sh`，它固化了三个**实测踩过的坑**：

| 坑 | 现象 | 已固化处理 |
|---|---|---|
| `~/.local` 里有另一套 torch/torchvision | `RuntimeError: operator torchvision::nms does not exist`，一 import transformers 就崩 | `export PYTHONNOUSERSITE=1` |
| 环境不在 conda 默认扫描路径 | `EnvironmentNameNotFound: Pytorch_for_LDBH`（实际在 `/work/.../.conda/envs/`） | 按绝对路径 `conda activate`，带候选目录兜底 |
| huggingface.co 被墙 | 模型下载卡死/超时 | `HF_ENDPOINT=https://hf-mirror.com`、`HF_HOME=/work/.../.cache/huggingface` |

确认路径配置：`configs/paths.yaml` 的 `active: cluster`，`cluster.data_root` 指向
`/work/2026/guotianhang/cognitive_decline_aug/data`。

> `torchaudio` 用 `--no-deps` 安装（环境里的 torch 是 2.13.0，直接装会把 torch 顶掉）。
> 只有音频轨需要它，文本轨缺了也能跑。

---

## Step 2 · 准备数据（集群 Linux shell 中执行，决定复现哪条基准）

### 2.0 零等待路径：用组内共享数据（无需申请）

`/work/shared/dataset/AD` 下已有 ADReSS / ADReSSo / NCMMSC2021_AD / TAUKADIAL 等副本。
一条命令接进项目（ADReSS 从 zip 解压，其余软链接、零拷贝）：

```bash
bash scripts/setup_shared_data.sh            # 挂载 + 完整性检查
bash scripts/setup_shared_data.sh --check    # 只检查不动文件

python -m src.data.prepare_data    --dataset adress  --raw_dir data/raw/adress
python -m src.data.prepare_ncmmsc  --raw_dir raw/ncmmsc_ad
python -m src.data.prepare_tjuad   --raw_dir raw/tjuad --task all
```

预期输出：

- ADReSS `156 条 / split {train:108, test:48} / label {0:78, 1:78}`
- NCMMSC `399 条 / 174 人 / {AD:114, MCI:132, HC:153}`
- TJU-AD 四个任务各 `~345 人 / 三类 {0:~124, 1:~135, 2:~87} / MoCA 均值 ~23.5 / 官方 split`
  （task_2_1 用作主线：中文图片描述，最接近 Cookie Theft）

> **TJU-AD 是中文主线的关键**：`/work/shared/dataset/AD/TJU-AD` 是组内采集的
> 天津数据，含 MoCA 8–30 连续分、三类标签、ASR 转录和官方 subject-level 划分，
> **不需要任何申请**。但它是临床数据，对外发表前请与数据所有者（likai）确认署名
> 与使用范围。


> 共享目录里 ADReSS 的解压版是 `root:700`（读不了），但同目录 zip 是 777，
> 所以脚本从 zip 解到自己的 `data/raw/adress`，并顺带复制 `2020Labels.txt`
> （test 集音频是平铺的，标签只能从这张表来）。

### 2.1 两个官方基准

两个官方基准，**数据格式不同，路线不同**：

| 数据集 | 人数 (train/test) | 转录 | 复现路线 |
|---|---|---|---|
| **ADReSS 2020** | 108 / 48 | 有人工 CHAT(.cha) | 推荐先做：文本轨直接可用，无需 ASR |
| **ADReSSo 2021** | 166 / 71 | 无，需 ASR | 音频轨 + 用 Whisper 生成转录 |

### 2.1 获取数据

- DementiaBank（TalkBank）需申请账号：https://dementia.talkbank.org/access/
- 申请通过后下载 ADReSS / ADReSSo 数据包
- **大文件走网盘**：`https://siat.dang.group/` → 上传到 `upload` → 集群上先建目录再拷：
  ```bash
  mkdir -p /work/2026/guotianhang/cognitive_decline_aug/data/raw
  cp /work/upload/<file> /work/2026/guotianhang/cognitive_decline_aug/data/raw/
  cd data/raw && tar -xf <file>    # 按实际压缩格式解压
  ```
- **不要 scp**（frp 只有 24Mbps、月配额 150G），更不要下载到本地

假设解压后结构（实际可能略有差异，脚本会自适应探测）：

```
data/raw/adress/
├── train/  AD_*.wav  CN_*.wav
├── test/   AD_*.wav  CN_*.wav
├── transcripts/  *.cha
└── adress.csv   # 含 File_ID, Label(AD/CN), MMSE
```

### 2.2 转成项目 JSONL

```bash
cd /work/2026/guotianhang/cognitive_decline_aug

# ADReSS：有 CHAT 转录，直接转（推荐先跑这个）
python -m src.data.prepare_data --dataset adress \
    --raw_dir /work/2026/guotianhang/cognitive_decline_aug/data/raw/adress

# ADReSSo：无转录，用 Whisper large-v3 生成（耗时，4090 上跑）
python -m src.data.prepare_data --dataset adresso \
    --raw_dir /work/2026/guotianhang/cognitive_decline_aug/data/raw/adresso \
    --asr whisper-1 --device cuda
```

输出在 `data/processed/<dataset>/`：`all.jsonl` + `official_split.jsonl`。
脚本会打印 split / label 分布和有转录的样本数——**检查这几个数字对不对**
（ADReSS 应有 156 条、ADReSSo 237 条）。

关键字段：
```json
{"sample_id":"...","speaker":"...","label":1,"transcript":"...","audio_path":"/work/...","split":"train","mmse":17.0}
```
`speaker` 由脚本从文件名自动抽取（ADReSS 的 `AD_363_...wav` → `363`），
是 subject-disjoint 划分防泄漏的关键；若你的数据集文件名不含 ID，需手动补这一列。

### 2.3 用官方划分（重要，决定能否和论文对比）

当前 `configs/exp0_baseline.yaml` 里 `official_split: null`，走的是按 seed 的
subject-disjoint 随机划分。若要复现官方 train/test 数字：

- 把 `split.official_split` 填成 `data/processed/<dataset>/official_split.jsonl` 的绝对路径
- 代码会按官方 train/val/test 分组（见 `src/common/splits.py:apply_official_split`）

### 2.4 没有授权数据时：先用公开转录跑通文本轨（可选，但推荐先做）

TalkBank 审批要等，但这期间可以先把**文本轨全链路**在真实转录上跑通，
把代码 bug 提前暴露。HF 镜像上有一份 498 条 Cookie Theft 转录
（`dementia` 256 / `control` 242，中位 100 词），结构与 Pitt 那批 500 样本一致：

```bash
# 集群上（hf-mirror 可达，huggingface.co 不可达）
mkdir -p data/raw/public
curl -sL -o data/raw/public/cookie_theft_498.json \
  "https://hf-mirror.com/datasets/MearaHe/dementiabank/resolve/main/Updated_Formatted_Dataset.json"

python -m src.data.import_transcripts \
  --src data/raw/public/cookie_theft_498.json \
  --name pitt_public --val-frac 0.2 --seed 42

python -m src.exp0_baseline.train_text --dataset pitt_public
```

> ⚠️ **这份数据没有 speaker ID、没有音频**，脚本会把每条样本当作独立说话人，
> 因此**无法保证 subject-disjoint**，结果只能用于验证"代码链路是否通"，
> 不能写进论文。正式数字必须用 TalkBank 授权的 ADReSS / ADReSSo / Pitt。
> 该限制会由脚本自动写进 `data/processed/<name>/manifest.json`。

已验证的参考值（BERT-base + 线性 SVM，5 seed，399/99 划分）：
`acc 0.750±0.043 / f1 0.764±0.037 / mcc 0.500±0.091 / auc 0.837±0.031`。
你跑出来应该在同一量级；差太远说明特征或划分出了问题。

---

## Step 3 · 跑 Exp0 基线（GPU 节点上跑；登录节点只能跑 CPU 的线性基线）

### 3.0 怎么上 GPU（登录节点没有 GPU）

`mu01` 是登录节点（80 核 CPU，`torch.cuda.is_available()` 为 False）；
`node01~node04` 各 8×RTX 4090 D，**需要从本机经跳板直连**（集群内部 key 不互通）：

```bash
# 本机一条命令即可，不用先登 mu01
ssh -J mu01 guotianhang@node03 'hostname; nvidia-smi -L | head -3'
# 实测：8 张 4090 D 空闲，GPU 可用 True
```

在 GPU 节点上执行实验时，tmux 要开在**节点**上，不是 mu01：

```bash
ssh -J mu01 guotianhang@node03
cd /work/2026/guotianhang/cognitive_decline_aug && source scripts/cluster_env.sh
tmux new -s exp        # 断线不影响
```

### 3.1 文本基线（两条，必须都跑）

```bash
# ① 线性基线：字符/词 n-gram TF-IDF + LinearSVC（CPU，最强也最稳）
python -m src.exp0_baseline.train_text_linear --dataset adress  --target label --analyzer word --ngram 1 2
python -m src.exp0_baseline.train_text_linear --dataset tjuad_2_1 --target label
python -m src.exp0_baseline.train_text_linear --dataset tjuad_2_1 --target binary
python -m src.exp0_baseline.train_text_linear --dataset tjuad_2_1 --target moca

# ② 神经探针：BERT[CLS] + LinearSVC（GPU；换中文要 --text-model bert-base-chinese）
python -m src.exp0_baseline.train_text --dataset adress --official-split auto
python -m src.exp0_baseline.train_text --dataset tjuad_2_1 --official-split auto \
       --text-model bert-base-chinese --target binary
```

> `--target`：`label` 三类 / `binary` 正常 vs 受损 / `moca` 连续回归。
> **两条都要跑**：同一批数据上，TF-IDF 与 [CLS] 的差距可能就是全部结论
> （TJU-AD 实测 AUC 0.704 vs 0.426）。

### 3.2 音频基线

```bash
python -m src.exp0_baseline.train_audio --dataset adress     --official-split auto
python -m src.exp0_baseline.train_audio --dataset tjuad_2_1  --official-split auto --target binary
python -m src.exp0_baseline.train_audio --dataset tjuad_2_1  --official-split auto --target moca
```

**四种特征口径**（`--audio-feat`），默认 `w2v` 保持与历史结果可比：

| 口径 | 维度 | 说明 |
|---|---|---|
| `w2v` | 768 | wav2vec2 时间均值池化（旧行为） |
| `w2v_stat` | 1536 | 均值 ‖ 标准差（标准差来自同一次 forward，几乎免费） |
| `temporal` | 61 | 停顿/语速/F0 抖动/能量稳定性/MFCC，纯 CPU |
| `both` | 1597 | 两者拼接 |

```bash
# 推荐的音频基线（ADReSS 上实测 AUC 0.809，优于单独 w2v 的 0.776）
python -m src.exp0_baseline.train_audio --dataset adress --official-split auto \
       --audio-feat both --tune on
```

`--tune`（默认 `auto`：非 `w2v` 口径自动开）在**训练集内部**用按 speaker 分组的
5 折 CV 选 (是否标准化, 保留维度 k, 正则 C)，测试集只预测一次。
不加这个，1536 维特征在 238 个样本上会退化到 AUC 0.48——比单特征还差。

**单特征可解释性**（判断特征到底有没有信号，而不是模型过拟合）：

```bash
python -m scripts.acoustic_report --dataset tjuad_2_1     # Spearman+置换检验+效应量
```

模型首次运行会从 HuggingFace 下载（`bert-base-uncased`、`bert-base-chinese`、
`facebook/wav2vec2-base-960h`），`cluster_env.sh` 已设 `HF_ENDPOINT=https://hf-mirror.com`。

输出：终端打印指标（+95% CI），JSON 写到 `outputs/exp0/`，文件名带数据集与 target。

**这一步的数字就是我们的 baseline**，后面增广实验都要和它比。已实测的参考值见
`认知下降数据增广研究备忘.md` 15.1 节。

---

## Step 4 · 跑 Exp1 文本增广（集群 Linux shell）

三段式：生成 → 过滤 → 评估。

### 4.1 配置 LLM 后端

编辑 `configs/exp1_text_aug.yaml`：

- **本地模型（推荐）**：`backend: local`，`local_model: /work/shared/plms/Qwen3.6`
  （27B，bf16 约 54G，需 4–6 张 4090D；`Qwen2.5-7B` 目录是空壳，别用）
- **API**：`backend: api`，并配好 API base/key（见 `generate.py` 对应分支）
- **环境**：生成用 `rl-algo`（transformers 5.24，无 torchvision 冲突）；
  `Pytorch_for_LDBH` 的 torchvision 与 torch 版本不匹配，import 多模态模型会报
  `operator torchvision::nms does not exist`

```bash
P=/work/2026/guotianhang/.conda/envs/rl-algo/bin/python
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 $P -m src.exp1_text_aug.generate \
    --dataset tjuad_2_1 --limit-per-target-class 50 --batch-size 4
```

### 4.2 执行

```bash
python -m src.exp1_text_aug.generate --dataset tjuad_2_1 --limit-per-target-class 50
python -m src.exp1_text_aug.filter   --dataset tjuad_2_1 --sim-backend ngram
python -m src.exp1_text_aug.evaluate
```

- `generate`：CoTAM 属性分解 + 目标 MoCA 分级；模式 `label_preserved` / `label_switched` /
  `severity_graded`；标记预算按 MoCA 分箱从**训练集**实时校准，逐条落盘
- `filter`：相似度（embed 或离线 ngram）+ atom 保持 + marker 分布 KS + self-BLEU
- `evaluate`：增广倍数扫描（1×/1.5×/2×/3×，**只在验证集选**），多种子 mean±std + RER + McNemar

产出与溯源：

```
outputs/exp1/generated_tjuad_2_1_moca.jsonl      # 合成样本（含 source_id/target_moca/budget）
outputs/exp1/generated_tjuad_2_1_moca.meta.json  # 本次用到的预算、模型、质量统计
outputs/exp1/filtered_tjuad_2_1.jsonl            # 过滤后
```

输出示例：
```
[factor=2.0]
  accuracy : 0.8100 -> 0.8571 (RER +24.8%, 95%CI [0.771, 0.929])
  McNemar  : b=3, c=7, p=0.3430 (不显著)
```

---

## Step 4b · 跑 Exp2 音频轴增广（一条龙）

前置：`librosa`、`sox`、`soundfile`（集群的 `Pytorch_for_LDBH` 环境里都有）。

```bash
# 全部四步：合成信号自检 -> 真实音频轴正交验证 -> 生成副本 -> 下游 CV
bash scripts/run_exp2.sh adress pause_trim:0.3
```

拆开跑（出问题时好定位）：

```bash
# 1) 纯 numpy 自检，不需要数据；改完变换逻辑先跑这个
python scripts/selftest_transforms.py

# 2) 真实音频上验证"只动目标轴"。判据：目标 dz>0.5 且 p<.05；轴外污染 ≤2 项
#    同时打印物理检查（时长比 / 稳定段 F0 比），用来区分"音频真变了"与"聚合口径变了"
python scripts/verify_transforms.py --dataset adress --n 10 \
    --only null_shift:10 pause_extend:0.3 pause_trim:0.3

# 3) 生成配对副本（默认只用官方 train，标 aug_of 防跨折泄漏）
python -m src.exp2_speech_aug.augment --dataset adress \
    --transform pause_trim:0.3 --out-dir outputs/exp2/aug_trim

# 4) 同文本轨的协议：speaker 分组 CV + dup 对照 + 逐折配对 Wilcoxon
python scripts/ablate_cv_audio.py --dataset adress --target binary \
    --aug outputs/exp2/aug_trim/augmented.jsonl --factors 1.0 1.5 2.0
```

**两条硬约束（都是踩过坑换来的）**
- 插静音必须用**文件自身的底噪**填充，不能用 `np.zeros`：VAD 阈值取自身百分位，
  零样本会把阈值拉下来，停顿反而检不出（README C26/C30）。
- `pause_trim` 的 cap 不得小于 **0.25s**：截到 0.15s 正好等于 VAD 最短停顿，
  等于把停顿删掉而不是截短（C31）。

---

## Step 4c · A1/B1/A2：效度与机制实验

### A1 · VAD 三口径对照
```bash
# 每个口径各跑一次（TJU-AD；ADReSS 把 dataset 换掉即可）
for vm in relative floor absolute; do
  python -m scripts.acoustic_report --dataset tjuad_2_1 --vad-mode $vm \
      --out outputs/exp0/acoustic_report_$vm.json
done
# 对照停顿族方向/显著性；核心 5 项应 5/5 同向（C60）
python -m scripts.vad_compare --dataset tjuad_2_1 \
    --reports outputs/exp0/acoustic_report_rel.json \
              outputs/exp0/acoustic_report_floor.json \
              outputs/exp0/acoustic_report_abs.json \
    --names relative floor absolute \
    --out outputs/exp0/vad_compare_tjuad.json

# 下游音频基线也要带上口径（缓存键含口径，不会读旧特征）
python -m src.exp0_baseline.train_audio --dataset tjuad_2_1 --official-split auto \
    --target binary --audio-feat temporal --vad-mode absolute --tune on
```

### A2 · 长度比剂量-反应
```bash
# 三档各生成一批（约 75 条/档）；再用同一 CV 协议比较 ΔAUC/ΔMAE
for r in 0.9 0.8 0.7; do
  python -m src.exp1_text_aug.generate --dataset tjuad_2_1 --backend local \
      --tag a2r${r/./} --length-ratio $r --limit-per-target-class 25 \
      --marker-retry 0 --no-budget
done
python -m scripts.length_dose_response --dataset tjuad_2_1 --target binary \
    --specs 0.9=outputs/exp1/generated_tjuad_2_1_a2r09_moca.jsonl \
            0.8=outputs/exp1/generated_tjuad_2_1_a2r08_moca.jsonl \
            0.7=outputs/exp1/generated_tjuad_2_1_a2r07_moca.jsonl \
    --factor 1.25 --out outputs/exp1/length_dose_response.json
```

### B1 · 配对反事实（RankSVM）
```bash
python -m scripts.pairwise_counterfactual --dataset tjuad_2_1 \
    --synth outputs/exp1/filtered_tjuad_2_1_atom_j.jsonl \
    --pair-source synth --out outputs/exp1/cv_pair_atom_j_synth.json
# pair-source: synth / real / all；三种都失败见 C61
```

### P3 · 四任务聚合（正结果，C65）
```bash
# 291 个 common speakers；单任务 / concat / ensemble 三臂同协议 CV
python -m scripts.multitask_aggregate --target binary --folds 5 --repeats 5 --seed 42 \
    --out outputs/exp0/multitask_agg_binary.json
# 换两个划分种子确认方向（42 / 7 / 2024）
python -m scripts.multitask_aggregate --target binary --seed 7 \
    --out outputs/exp0/multitask_agg_binary_seed7.json
# MoCA 回归目标
python -m scripts.multitask_aggregate --target moca --seed 42 \
    --out outputs/exp0/multitask_agg_moca.json
```

### 主图
```bash
python -m scripts.plot_main_figures   # -> outputs/figs/
```

---

## Step 4d · 英文 LSLP/DECT 线（并行协作者，一键脚本）

```bash
# LSLP 生成（gen venv）→ 池化/QC → dup/shuffle 对照 → BioBERT 四臂 × 8 seeds
bash scripts/run_exp1_dect.sh adresso   # ADReSSo 166/71
bash scripts/run_exp1_dect.sh adress    # ADReSS  108/48
```

这条线的核心教训：**必须报 dup（复制真实文本）对照**。ADReSSo 上 dup +5.8pp 大于 LSLP +3.7pp；
ADReSS 上排序相反且测试集只有 48 人。下一步是 5 折 CV × 8 种子（speaker 分组）再判臂间差异。

---

## Step 5 · 读懂结果（避免踩坑）

1. **别只看绝对准确率**：用 RER = 增益/(100−基线) 消除基线高低影响，才能跨方法比。
2. **看 mean±std 和 CI**：测试集只有 48–71 人，单点 accuracy 可能是噪声（备忘 8.3 的教训）。
3. **看 McNemar p 值**：p<0.05 才算显著；p 大说明"提升"可能是几个样本 flipping。
4. **倍数别贪多**：文献普遍 2× 最佳，3× 以上常掉点（合成伪影）。

具体量化方法见 `../认知下降数据增广研究备忘.md` 第 8.3 节。

---

## Step 6 ·（可选）用 tmux 挂长任务

```bash
bash scripts/run_exp0_tmux.sh
tmux attach -t exp0          # 查看进度
nvi                          # 监控 GPU
```

---

## 现在的状态与下一步

**完整状态与决策日志见 [`README.md`](README.md) §2 / §5 / §8。** 这里只留一张速查表：

| 实验 | 状态 | 本手册对应 |
|---|---|---|
| 数据预处理 | ✅ ADReSS / NCMMSC / TJU-AD 全跑通（共享盘，无需申请） | Step 2 |
| Exp0 文本基线 | ✅ ADReSS 0.750/0.880、TJU-AD 0.704；BERT-chinese 探针失效（0.426） | Step 3 |
| Exp0 音频基线 | ✅ ADReSS both 0.809、TJU-AD temporal 0.620（≈单特征上限） | Step 3 |
| Exp1 反事实文本增广 | ❌ 已结案：9 个臂 × 2 目标 × 2 容量，无一致增益；自由改写显著有害（README C18-C25/C59） | Step 4 |
| Exp2 音频轴（受控信号变换） | ❌ 已结案：trim 显著有害、extend/noise 中性；absolute VAD 下结论复现（C35/C36/C62） | Step 4b |
| A1 VAD 效度 | ✅ 中英双数据集，核心停顿特征三口径同向（C60） | Step 4c |
| A2 长度剂量-反应 | 🔄 生成中，分析脚本就绪 | Step 4c |
| B1 配对反事实 | ⚠️ 线性 RankSVM 首轮失败（C61），BERT 级对比模型待定 | Step 4c |

**建议的推进顺序**：A2 剂量-反应出图 → B1 再试一次 BERT 对比 → P3 四任务聚合
→ 写"标记效度 + 增广边界"的测量章节。文本/音频增广不再投入新预算。

**当前阻塞**：无（隧道已恢复）。TJU-AD 发表授权需与数据所有者确认。

复现中任何一步卡住，把终端输出发我，我按报错定位。
