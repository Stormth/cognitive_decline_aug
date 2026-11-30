# 认知下降数据增广（MCI / AD）

面向老年人自发性言语的**可控数据增广**：把"认知严重度"从"人"里解耦出来，
生成配对的、可检验的增广样本，并在小样本协议下量化增益。

- 仓库：**https://github.com/Stormth/cognitive_decline_aug**
- 集群：`/work/2026/guotianhang/cognitive_decline_aug`（`ssh -J mu01 guotianhang@node03`，8×4090D）
- 数据纪律：**真实数据只放集群**；本机只跑代码与 toy 自检。`data/`、`outputs/` 已 gitignore。

> **本文件是项目的单一事实源（single source of truth）。**
> 每次推进研究，**必须**在本文件更新三处：`§2 当前结论`、`§5 决策日志`、`§8 下一步`。
> 目的：任何人（或 agent）读这一个文件就能接手，不必翻聊天记录。

---

## 0. 给协作 agent 的 30 秒读法

1. **先读 `§2`**：哪些结论已经有实测支撑、哪些还是假设。**不要重复跑 §2/§4 里已有数字的实验。**
2. **改代码前读 `§5` 最后一条**：那里写着上一轮为什么这么改、踩过什么坑。
3. **任何新结论必须可追溯**：要么指向 `outputs/` 下的 JSON，要么把数字写进 `§2`，并注明划分与样本量。
4. **不要碰测试集**：增广倍数、阈值、模型选择一律在 val 上做；test 只评一次（见 `§3.6`）。
5. 复现步骤看 [`REPRODUCE.md`](REPRODUCE.md)；本文件只讲**思路与状态**。

---

## 1. 研究问题与三条假设

**问题**：MCI/AD 语音数据极少（ADReSS 训练集 108 人，TJU-AD 单任务 345 条），
且"认知严重度"与"说话人身份/年龄/录音条件"完全混杂。直接做 TTS/LLM 增广，
生成的是"另一个人的另一种病"，增益无法归因。

**H1（双轴解耦）**：把增广拆成两条正交轴——**老年声学轴**（音色/语速/韵律，由 TTS 控制）
与**认知严重度轴**（词汇/句法/话语标记，由文本控制）——比单轴增广更有效，
因为分类器可利用的判别信息主要集中在语义-话语层，而声学层只需"不引入伪影"。

**H2（显式不流畅控制）**：用**显式 marker schema**（原子-标记-严重度-任务）驱动生成，
并在过滤阶段做**分布匹配**，可以避免 LLM 的两大失效模式：过度干净（无标记）与卡通化（满屏"嗯"）。

**H3（配对反事实更有信息量）**：同一说话人、同一组事实原子、只改认知状态的
**最小对立对**（label-preserved / label-switched），比独立采样生成更能提升小样本分类器，
因为它把"人"这个 nuisance 变量固定住了。

---

## 2. 当前结论（截至 2026-11-30）

| # | 结论 | 证据 | 状态 |
|---|---|---|---|
| C1 | **61 维时序声学特征实现正确** | ADReSS 官方划分：`temporal` 仅 8 维有效即达 AUC 0.708，`both`(w2v+temporal) 0.809 > 旧 w2v 0.776 | ✅ 实测 |
| C2 | **音频里的认知信号接近一维** | TJU-AD：测试集单特征 `articulation_rate` AUC 0.646 ≈ 61 维多变量 0.620；13/61 维 p<0.05 且全在停顿族 | ✅ 实测 |
| C3 | **TJU-AD task_2_1 的文本信号强于音频** | 文本 TF-IDF 二分类 AUC 0.704 / MoCA MAE 2.775（均值基线 3.073）；音频 w2v 0.575 | ✅ 实测 |
| C4 | **增广先在文本轨验证** | 由 C2+C3：音频维度扩展边际收益低，先把"严重度轴可控性"在文本上做干净 | ✅ 决策 |
| C5 | **中文不能用 BERT[CLS] 探针** | `bert-base-chinese` 在 TJU-AD 二分类 AUC 0.426（近随机），同数据 TF-IDF 0.704 | ✅ 实测 |
| C6 | **MoCA 分级生成比三分类标签更合理** | 标签只有 3 档且与说话人混杂；MoCA 8–30 连续且与三类严格单调，可做梯度控制 | 🔄 本轮实施 |
| C7 | **Qwen2.5-7B 不可用（空壳）** | `/work/shared/plms/Qwen2.5-7B` 仅 16K（只有 tokenizer_config.json）；改用 `Qwen3.6`(27B) | ✅ 实测 |

> 一句话现状：**基线可信、音频到头、文本还有空间；正在把 Exp1 从"三分类跳档"改成"MoCA 梯度 + 显式标记预算"。**

---

## 3. 方法：一条流水线 + 六个关键设计决策

```
真实语料(train only)
   │  ① 抽事实原子 + marker（不流畅标记）
   ▼
marker 统计 ──► ② 按 MoCA 分箱校准"标记预算"（每 100 字次数）
   │
   ▼
③ 目标状态 = MoCA 分数（不是诊断标签）
   │  ④ CoTAM 三步：原子分解 → 标记增删计划 → 重写
   ▼
合成文本（附 source_id / target_moca / budget，可追溯）
   │  ⑤ 过滤：相似度 + atom 保持 + marker 分布 KS + self-BLEU
   ▼
增广训练集 ──► ⑥ 三目标评估（label / binary / moca）+ RER/CI/McNemar
```

**决策 1 · 目标是 MoCA，不是标签。**
标签跳档（HC↔AD）生成的是"另一个人"，只有 MoCA 的连续偏移才是"同一个人的病程"。
`label_switched` 用于构造对立对，`severity_graded` 用于构造梯度对（ΔMoCA=4）。

**决策 2 · prompt 里禁止出现诊断词。**
"阿尔茨海默/痴呆/MCI"一旦写进 prompt，生成文本会把它们写出来，分类器直接抄标签。
只允许用**可观察的言语行为**描述状态（找词困难、模糊指称、重复、句子片段化、话题漂移）。

**决策 3 · 标记预算来自真实语料，不是手写常数。**
`calibrate_budget()` 按 MoCA 分箱统计真实转录的每百字 marker 率，直接写进 prompt。
这样"分布对齐"才有可检验对象：过滤阶段用同一套 marker 做 KS 检验。

**决策 4 · 说话人恒常。**
age/sex/edu 原样进 prompt，明确要求"同一个人、同一张图"。
这是 H1 的前提：声学轴交给 TTS，文本轴不该顺手把说话人也换掉。

**决策 5 · 只用 train 生成，val 选用，test 只评一次。**
官方划分优先（`official_split: auto`）；无官方划分时按 speaker 分组划分。
增广倍数 1.0/1.5/2.0/3.0 在 val 上选，报告多种子 mean±std + bootstrap CI + McNemar。

**决策 6 · 小样本必须内层调参。**
`src/common/small_sample.py`：训练集内 GroupKFold 选（是否标准化、保留维数 k、正则 C），
测试集只预测一次。不这么做，1536 维特征在 238 样本上会退化到 AUC 0.48。

---

## 4. 已实测数字（别重复跑）

官方划分，测试集只评一次。完整命令见 `REPRODUCE.md` §3。

| 数据集 | 任务 | 模型/特征 | 指标 | 数值 |
|---|---|---|---|---|
| ADReSS | 二分类 | TF-IDF word 1–2gram + LinearSVC | acc / AUC | **0.750 / 0.880** |
| ADReSS | 二分类 | BERT-base [CLS] + LinearSVC | acc / AUC | 0.729 / 0.790 |
| ADReSS | 二分类 | wav2vec2 均值池化 | acc / AUC | 0.667 / 0.776 |
| ADReSS | 二分类 | w2v + 61 维时序（both, tuned） | AUC | **0.809** |
| ADReSS | 二分类 | 仅 61 维时序（8 维有效） | AUC | 0.708 |
| TJU-AD 2_1 | 二分类 | TF-IDF + LinearSVC | AUC | **0.704** |
| TJU-AD 2_1 | 三分类 | TF-IDF + LinearSVC | acc | 0.437 |
| TJU-AD 2_1 | MoCA 回归 | TF-IDF + Ridge | MAE（均值基线 3.073） | **2.775** |
| TJU-AD 2_1 | 二分类 | BERT-chinese [CLS] | AUC | 0.426 |
| TJU-AD 2_1 | 二分类 | wav2vec2 均值池化 | AUC | 0.575 |
| TJU-AD 2_1 | 二分类 | 61 维时序（tuned） | AUC / MCC | **0.620 / 0.179** |
| TJU-AD 2_1 | MoCA 回归 | w2v_stat | ρ / MAE | 0.304 / 2.988 |

单特征（TJU-AD，Spearman vs MoCA）：`pause_ratio −0.223 (p=.001, 单特征 AUC 0.640)`、
`speech_ratio +0.221`、`pause_median −0.193`；13/61 维 p<0.05，**全部落在停顿族**。

工程实测：音频特征缓存 1m33s → **6s**（15×，键含数据指纹防陈旧）。

---

## 5. 决策日志（append-only，最新在上）

### 2026-11-30 · Exp1 改中文 + MoCA 分级
- **改**：`prompts.py` 重写为中英双语模板，目标从"HC/MCI/AD"改为 **MoCA 分数**；
  新增"禁止诊断词"硬约束、说话人属性注入、长度约束（原话 ±20%）。
- **改**：`generate.py` 三种模式（preserved / switched / graded）、按目标类别均衡采样、
  批量推理、落盘溯源字段（`target_moca` / `budget` / `prompt_version` / `len_ratio`）。
- **改**：`markers.py` 支持逐条语种判断与中文重复检测，新增 `calibrate_budget()`（按 MoCA 分箱算预算）。
- **改**：`filter.py` 改为按 `source_id` 回查原文、支持离线 n-gram 相似度兜底、marker 率按字数归一。
- **环境**：`/work/shared/plms/Qwen2.5-7B` 是空壳（16K），改用 `/work/shared/plms/Qwen3.6`（27B，bf16 约 54G，需 4–6 张卡）。
  `Pytorch_for_LDBH` 环境的 torchvision 与 torch 2.14 不匹配（`torchvision::nms` 缺失），
  且 Qwen2.5-Omni 不可用；**生成用 `rl-algo` 环境**（torch 2.15+cu132 / transformers 5.24，无 torchvision 冲突）。
- **待验**：Qwen3.6 生成速率与中文改写质量（首批 50/类）。

### 2026-11-30 · 音频特征结论封板（P0 结束）
- VAD 阈值改为按文件动态范围自适应：`floor + clip(0.35×range, 5, 12)`。
  固定 `peak−32 dB` 会把低 SNR 录音整条判静音（speech_ratio 0.47→0.10，改后 0.51）。
- 结论 C1/C2 成立 → **音频轨不再加维度**，中文音频提升改走"四任务聚合"（P3）。

### 2026-11-29 · 转向组内共享数据，作废所有申请线
- `/work/shared/dataset/AD` 已有 ADReSS / ADReSSo / NCMMSC2021_AD / TAUKADIAL / ADReSS-M / **TJU-AD**，
  与项目同盘（`/dev/sda` ext4，读 2.2GB/s），软链接挂载、零拷贝。
- **TJU-AD 成为中文主线**：388 人、MoCA 8–30、三类标签、ASR 转录、官方 subject-level 划分。
  PROCESS-2 / TalkBank 申请线**作废**（不是"等审批"，是不需要了）。
- ADReSS 共享目录解压版是 `root:700` 读不了，但同目录 zip 可读 → 脚本从 zip 解到自己的 `data/raw`。

### 2026-11-29 · 仓库与环境
- `.gitignore` 的 `data/` 未锚定根目录，导致 `src/data/` 被忽略、集群 clone 后 `ModuleNotFoundError`；
  改为 `/data/`、`/outputs/` 并加自检守卫。
- 集群三坑固化进 `scripts/cluster_env.sh`：`PYTHONNOUSERSITE=1`（`~/.local` 有另一套 torch/torchvision）、
  conda env 在 `.conda/envs/` 需绝对路径、`HF_ENDPOINT=https://hf-mirror.com`。

### 2026-11-23 · 项目初始化
- 定下双轴解耦 + marker schema + 量化协议（RER/CI/McNemar）的总体框架。

---

## 6. 数据资产

| 数据集 | 语言 | 规模 | 关键字段 | 位置 |
|---|---|---|---|---|
| **TJU-AD** | 中 | 388 人 × 4 任务（单任务 ~345 条） | MoCA 8–30、三类、ASR 转录、官方划分 | `/work/shared/dataset/AD/TJU-AD` |
| ADReSS 2020 | 英 | 108 train / 48 test | 人工 CHAT 转录、MMSE | `/work/shared/dataset/AD/ADReSS` |
| ADReSSo 2021 | 英 | 166 / 71 | 无转录（需 ASR） | 同上 |
| NCMMSC2021-AD | 中 | 399 条 / 174 人 | 三类（AD/MCI/HC） | `/work/shared/dataset/AD/NCMMSC2021_AD` |
| TAUKADIAL | 多语 | — | — | 同上 |
| ADReSS-M | 多语 | — | — | 同上 |
| pitt_public | 英 | 498 条 | **无 speaker ID、无音频**，仅联调 | HF 镜像 |

处理后在 `data/processed/<dataset>/`：`all.jsonl` + `official_split.jsonl` + `manifest.json`。
记录字段：`sample_id / speaker / label / label_bin / moca / transcript / audio_path / age / sex / edu`。

> **TJU-AD 是临床数据**：对外发表前需与数据所有者（likai）确认使用范围与署名。

---

## 7. 工程约定与已知坑

| 事项 | 约定 |
|---|---|
| 数据 | 零拷贝软链；`scripts/setup_shared_data.sh` 一条命令挂载 + 完整性检查 |
| 长跑前 | `python scripts/check_data.py`：校验 audio_path 存在/非空、speaker 无泄漏 |
| 特征 | `src/common/feature_cache.py` 缓存，键含数据指纹（路径+文件大小），防陈旧 |
| 环境（分析） | `Pytorch_for_LDBH`：torch 2.13/2.14 + sklearn 1.7 + transformers 5.20 |
| 环境（生成） | `rl-algo`：torch 2.15+cu132 + transformers 5.24，无 torchvision 冲突 |
| 模型 | `/work/shared/plms/Qwen3.6` 可用；`Qwen2.5-7B` 是空壳；`Qwen2.5-Omni-7B` 在 Pytorch_for_LDBH 里 import 失败 |
| Git | 集群直连 GitHub 可用；偶发挂起用 `git fetch --depth=1` |
| 传输 | 大文件走网盘 `https://siat.dang.group/`，**不要 scp**（frp 24Mbps / 月 150G） |

---

## 8. 下一步（按优先级，含验收标准）

**P1 · Exp1 中文 + MoCA 分级（进行中）**
- [x] prompt 双语化 + MoCA 目标 + 禁诊断词
- [x] `calibrate_budget` 按 MoCA 分箱校准
- [ ] Qwen3.6 生成 50/类，人工+自动检查改写质量（长度比、atom 保持、marker 率、有无诊断词泄漏）
- [ ] 放大到 1.0/1.5/2.0/3.0 倍数扫描 + RER/bootstrap/McNemar
- **验收**：至少一个倍数在 val 上稳定优于 1.0×，且 test 上 McNemar p<0.1 或 CI 不跨 0；
  报告里必须同时给出"合成 vs 真实"的 marker 率对照表。

**P2 · 复现既有增广方法的增益（对照）**
- 在 ADReSS（48 人 test）上复现 CoSTA / Rashidi 的增益幅度，作为我们方法的参照带。

**P3 · TJU-AD 四任务聚合**
- 同一被试 4 个任务的特征拼接/多任务学习，替代"加更多声学维度"。

**用户侧**：给 `likai` 发消息确认 TJU-AD 使用范围与署名（发表许可）。

---

## 9. 目录与常用命令

```
cognitive_decline_aug/
├── configs/            # paths.yaml（数据/输出根）、exp0_baseline.yaml、exp1_text_aug.yaml
├── src/
│   ├── common/         # config / metrics(RER,CI,McNemar) / splits / small_sample / feature_cache
│   ├── data/           # prepare_*（ADReSS/NCMMSC/TJU-AD）、acoustic_features、markers
│   ├── exp0_baseline/  # train_text_linear（TF-IDF）、train_text（BERT 探针）、train_audio
│   ├── exp1_text_aug/  # prompts / generate / filter / evaluate
│   └── exp2_speech_aug/# 语音轨接口占位
├── scripts/            # setup_shared_data / check_data / acoustic_report / diag_tfidf / smoke_test
├── data/  outputs/     # 集群才有真实内容（gitignore）
└── README.md · REPRODUCE.md
```

```bash
# 文本基线（CPU 即可）
python -m src.exp0_baseline.train_text_linear --dataset tjuad_2_1 --target binary
# 音频基线（GPU 节点）
python -m src.exp0_baseline.train_audio --dataset adress --official-split auto --audio-feat both
# Exp1：生成 → 过滤 → 评估
python -m src.exp1_text_aug.generate --dataset tjuad_2_1 --limit-per-target-class 50
python -m src.exp1_text_aug.filter   --dataset tjuad_2_1
python -m src.exp1_text_aug.evaluate
# 本机自检（toy 数据，不碰真实数据）
bash scripts/smoke_test.sh
```
