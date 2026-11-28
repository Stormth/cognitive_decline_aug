# 认知下降数据增广实验项目

面向老年人认知下降（MCI/AD）检测的可控数据增广复现框架。配套文档：`../认知下降数据增广研究备忘.md`。

仓库：**https://github.com/Stormth/cognitive_decline_aug**
集群拉取：`git clone https://github.com/Stormth/cognitive_decline_aug.git`

> **怎么复现？** 看 [`REPRODUCE.md`](REPRODUCE.md) —— 从数据准备到跑出 Exp0/Exp1 结果的 6 步手册。

> **数据纪律：真实数据只放集群 `/work/2026/guotianhang/cognitive_decline_aug/data/`。**
> 本地仓库只存代码和 dry-run 生成的 toy 自检输出，**不要把任何真实数据放到本地**。
> 代码层面已强制：`load_paths()` 的 `data_root` 永远取集群路径，本机即使把
> `active` 切成 `local` 也无法从本地目录读数据。

## 核心设计

- **双轴解耦**：老化声学轴 × 认知严重度轴，生成"老但认知正常"对照样本
- **显式不流畅**：marker schema 同时驱动文本与 TTS 的停顿/事件序列
- **严格评测**：subject-disjoint 划分、多种子 mean±std、bootstrap CI、McNemar、RER
- **反事实配对**：CoTAM 属性分解 + DECT LSLP（label-preserved / label-switched）

## 实验路线（对应备忘 Exp0–Exp5）

| 实验 | 状态 | 内容 |
|---|---|---|
| Exp0 | ✅ 已实现 | ADReSSo 文本/音频基线，固定划分与评测协议 |
| Exp1 | ✅ 已实现 | 标记抽取 + CoTAM/LSLP 反事实文本生成 + 过滤 + 倍数扫描 |
| Exp2 | ⏳ 占位 | F5-TTS + cognition embedding（CoSTA-lite） |
| Exp3 | ⏳ 占位 | MAGIC-TTS 式停顿控制 + DisSpeech 式事件 token |
| Exp4 | ⏳ 待做 | 同一 marker schema 驱动文本+语音联合生成，一致性检查 |
| Exp5 | ⏳ 待做 | GRPO/DPO 多奖励对齐 + 临床偏好 |

## 快速开始

### 1. 本机自检（Windows，不接触真实数据）

本机是 Windows，在 PowerShell 里运行（或双击 bat）：

```powershell
cd C:\Users\gth15\WorkBuddy\2026-11-23-18-37-18\cognitive_decline_aug
.\scripts\smoke_test.bat
```

Git Bash / WSL 用户也可 `bash scripts/smoke_test.sh`。
看到 `ALL PASSED` 即链路正常。所有脚本支持 `--dry-run`：toy 数据在内存里生成，
输出只写到本地 `outputs/`（日志与 toy 结果，**不是数据**）。本机**不做、也不该做**
真实数据的读取与存放。

### 2. 集群环境（参考 `D:/Study/知识库/先进院集群环境配置指南.md`）

集群已有 `Pytorch_for_LDBH` 环境（Python 3.10 + torch 2.x/CUDA 12.1 + pandas/sklearn）。只需补充安装：

```bash
# 在计算节点上，先把代码同步到集群（代码可以放本地仓库，数据绝不）
cd /work/2026/guotianhang/cognitive_decline_aug
bash scripts/setup_cluster_env.sh
```

要点：
- node01~04 各有 **8× RTX 4090 D**，算力充足
- 缓存目录必须指向自己（脚本已处理 `CondaToSPermissionError`）
- 用 tmux 跑长任务：`bash scripts/run_exp0_tmux.sh`，`tmux attach -t exp0` 查看
- **大文件传输**：`https://siat.dang.group/`（siat / siat.dang.group）→ 上传到 `upload` → 集群 `cp /work/upload/<file> /work/2026/guotianhang/cognitive_decline_aug/data/raw/`。**不要 scp**（frp 只有 24Mbps、月配额 150G），**更不要下载到本地**
- GPU 监控：`nvi` / `nvitop`

### 3. 数据准备（在集群上完成，不要放本地）

所有数据的存放、预处理、划分都**只在集群** `/work/2026/guotianhang/cognitive_decline_aug/data/` 下进行：

- 原始数据：`data/raw/<dataset>/`（从网盘 upload 目录 `cp` 过来）
- 处理后数据：`data/processed/<dataset>/`，JSONL 格式，每行一条：

```json
{"sample_id":"s0001","speaker":"spk000","label":1,"transcript":"...","audio_path":"/work/2026/guotianhang/cognitive_decline_aug/data/raw/adresso/s0001.wav"}
```

- `speaker` 字段**必须**有：用于 subject-disjoint 划分，防说话人泄漏
- `label`：1=AD/ADRD，0=HC；多分类请相应改 configs
- `audio_path` 必须是集群上的绝对路径
- 数据集目录名在 `configs/paths.yaml` 的 `datasets` 里配置

官方数据：ADReSS/ADReSSo（DementiaBank）、Pitt Corpus；中文 NCMMSC-AD / MECSD / PUTH-AD / MCGD。

### 4. 跑实验（在集群上）

```bash
cd /work/2026/guotianhang/cognitive_decline_aug

# Exp0 基线
python -m src.exp0_baseline.train_text --config configs/exp0_baseline.yaml
python -m src.exp0_baseline.train_audio --config configs/exp0_baseline.yaml

# Exp1 文本增广（生成 -> 过滤 -> 评估）
python -m src.exp1_text_aug.generate --config configs/exp1_text_aug.yaml
python -m src.exp1_text_aug.filter   --config configs/exp1_text_aug.yaml
python -m src.exp1_text_aug.evaluate --config configs/exp1_text_aug.yaml
```

## 量化报告说明（备忘 8.3）

`src/common/metrics.py` 实现了完整报告：

- **RER** = 增益/(100−基线)：消除基线高低影响，跨方法可比
- **bootstrap 95% CI**：单点准确率不可信，必须有区间
- **McNemar**：同一测试集配对比较，检验增益是否显著
- **多种子 mean±std**：默认 5 个种子（42–46）

输出示例：
```
[factor=2.0]
  accuracy : 0.8100 -> 0.8571 (RER +24.8%, 95%CI [0.771, 0.929])
  McNemar  : b=3, c=7, p=0.3430 (不显著)
```

## 目录结构

```
cognitive_decline_aug/          # 本地仓库：只放代码
├── configs/           # 路径与实验配置（local 仅自检，不含 data_root）
├── src/
│   ├── common/        # 配置、量化指标、subject-disjoint 划分、IO
│   ├── data/          # prepare_data（原始数据→JSONL）、数据加载、marker schema
│   ├── exp0_baseline/ # 文本/音频基线
│   ├── exp1_text_aug/ # prompt/生成/过滤/评估
│   └── exp2_speech_aug/ # 语音轨接口占位
├── scripts/           # smoke_test.bat(Windows自检)/.sh、setup_cluster_env.sh、run_exp0_tmux.sh
├── data/              # 占位目录，本地请勿放真实数据！
└── outputs/           # 本机仅 dry-run toy 输出；集群为实验结果
```

真实数据目录（集群）：
```
/work/2026/guotianhang/cognitive_decline_aug/data/
├── raw/<dataset>/
└── processed/<dataset>/
```

## 待拍板（来自备忘 16 节）

1. 语言/数据：英文 ADReSS(o) 复现，还是直接中文 NCMMSC-AD/MECSD？
2. 优先轨道：文本轨（已就绪）还是语音轨（接口占位）？
3. 目标产物：可复现 baseline+消融框架，还是直接会议论文？

确定后即可把 Exp2/3 的占位替换为实现，并接入中文 marker schema。
