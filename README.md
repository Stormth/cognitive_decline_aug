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
| C8 | **中文 ASR 转录里只有"词汇-句法"类标记可测** | TJU-AD 真实转录的 `vague_reference / word_finding_fail / pause_mark` 全为 0；可测的只有 `filler / repetition / short_sentence` | ✅ 实测 |
| C9 | **标记计数口径会把预算抬高约 2 倍** | 把"这个孩子"里的指示代词计入 filler 时真实速率 5.8/100 字；只计停顿位置的填充后是 3.2/100 字 | ✅ 实测 |
| C10 | **"每百字速率"喂给模型会被当成增量** | v1 用速率、v2 用整段总次数，两版 filler 都仍高于真实 1.3–2.3 倍；重复始终偏低（0.1–0.8 vs 真实 1.2–1.7） | ✅ 实测 |
| C11 | **首个增广结果：方向为正、幅度小、不显著** | TJU-AD 二分类，test 71 人：acc 0.704→0.732（RER +9.5%）、MCC 0.262→0.330、AUC 0.678→0.699；McNemar b=1,c=3,p=0.63 | ✅ 实测（v1，88 条合成） |
| C12 | **闭环能把 filler 拉回，但对 repetition 无效** | filler 4.71→3.60（真实 2.57），repetition 0.21→0.61（真实 1.32，只到目标的 46%）；91/120 首轮偏离，重写后仍 76/120 | ✅ 实测（v3） |
| C13 | **"选倍数"本身是方差来源** | 同一 val（48 人）上：v1 选出的倍数 acc +2.1pp / AUC +0.7pp；v3 在 1.44× 下 acc −3.8pp 但 AUC **+7.8pp** | ⚠️ 协议问题 |

> 一句话现状：**基线可信、音频到头、文本还有空间；Exp1 已跑通并拿到"方向为正但不显著"的结果，
> 两个真瓶颈：① repetition 靠 prompt 控不住；② val 只有 48 人，倍数选择本身噪声很大。**

---

## 3. 方法：一条流水线 + 七个关键设计决策

```
真实语料(train only)
   │  ① 抽事实原子 + marker（不流畅标记）
   ▼
marker 统计 ──► ② 按 MoCA 分箱校准"标记预算"（每百字速率 → 整段总次数）
   │
   ▼
③ 目标状态 = MoCA 分数（不是诊断标签）
   │  ④ CoTAM 三步：原子分解 → 标记增删计划 → 重写
   ▼
⑤ 闭环校验：数一遍实际标记，偏离 >50% 就带着差值重写
   │
   ▼
合成文本（附 source_id / target_moca / budget / 实际 markers，可追溯）
   │  ⑥ 过滤：相似度 + atom 保持 + marker 分布 KS + self-BLEU
   ▼
增广训练集 ──► ⑦ 三目标评估（label / binary / moca）+ RER/CI/McNemar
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

**决策 7 · 标记数要闭环校验，不能只写在 prompt 里。**
LLM 对"重复 4 次"这类**数量**指令执行很差（实测只出 0–0.8 次）。
生成后立刻按同一套正则数一遍，偏离容差 >50% 就带着"实际 vs 目标"重写一次；
落盘时同时保存 `budget_total` 与 `markers` 实际计数，可审计、可做消融。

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

### Exp1 首次增广结果（TJU-AD 2_1，二分类，v1 配置）

协议：官方 train 238 → 按 speaker 切 train 190 / val 48；官方 test 71 只评一次；
合成 150 条 → 过滤保留 88 条；只在 1.5× 内扫描（池子不够 2×）。

| 指标 | 基线（真实 190） | +88 条合成 | Δ | RER | 95% CI（增广后） |
|---|---|---|---|---|---|
| accuracy | 0.7042 | 0.7324 | +2.8pp | +9.5% | [0.620, 0.831] |
| f1 | 0.8000 | 0.8224 | +2.2pp | +11.2% | [0.734, 0.895] |
| mcc | 0.2621 | 0.3303 | +0.068 | +9.2% | [0.070, 0.557] |
| auc | 0.6775 | 0.6993 | +0.022 | +6.7% | [0.556, 0.825] |

McNemar：b=1, c=3, **p=0.63**（不显著；71 人测试集上只有 4 个不一致对）。
基线 AUC 与 §4 表里的 0.704 不同，是因为这里从官方 train 里切了 20% 作 val，训练集变小。

增广质量：事实保持（字符覆盖）0.771、长度比 0.90（p10 0.74 / p90 1.04）、
诊断词泄漏 0/150、CoTAM JSON 解析成功 149/150、self-BLEU 0.43。

---

## 5. 决策日志（append-only，最新在上）

### 2026-11-30 · 闭环版本（v3）跑完：repetition 控不住，倍数选择有方差
- **v1/v2/v3 三版对照**（同为 TJU-AD 2_1，v3 是唯一用"修正口径 + 整段总次数 + 闭环重写"的版本）：

  | 版本 | n | filler（合成/真实） | repetition | short_sent | 平均相对偏差 | 事实保持 | 长度比 |
  |---|---|---|---|---|---|---|---|
  | v1 速率预算 | 150 | 4.71 / 2.57 | 0.21 / 1.32 | 3.11 / 1.37 | 1.42 | 0.77 | 0.98 |
  | v2 总次数 | 150 | 5.38 / 2.57 | 0.60 / 1.32 | 2.47 / 1.37 | 1.08 | 0.78 | 0.92 |
  | v3 总次数+闭环 | 120 | **3.60** / 2.57 | **0.61** / 1.32 | 2.82 / 1.37 | **0.96** | 0.76 | 0.81 |

- **结论**：闭环对 filler 有效（4.71→3.60，已接近真实 2.57），对 repetition 基本无效
  （0.61 vs 目标 1.32）。重写后统计：filler 只有 19% 的样本超目标、均值 −0.34（略低）；
  repetition 只有 2% 超目标、均值 **−1.26**——模型系统性地"少说重复"，
  这是后训练对逐字重复的强抑制，不是 prompt 写法问题。
  → 下一版要么**规则化注入**（在从句边界复制实词，确定性可控），要么把 repetition 当协变量而不是控制目标。
- **代价**：闭环让长度比降到 0.81（重写倾向压缩），需要在 repair prompt 里补长度约束。
- **评估侧**：v3 过滤后 84 条，只能评到 1.44×；val 上 acc −3.8pp 但 AUC +7.8pp。
  48 人的 val 上"按 accuracy 选倍数"本身就有 ±3pp 的抖动 → 见 C13。
  下一轮把选择准则改成 **MCC/AUC**，并同时报告全部倍数（不做单点挑选）。

### 2026-11-30 · Exp1 首个端到端结果 + 三个测量/控制问题
- **跑通**：Qwen3.6 生成 150 条（50/类，2 种模式），过滤保留 88 条，评估得到首个正增益（见 C11）。
- **发现 1（口径）**：`这个孩子` 的"这个"被当作填充词，真实 filler 率虚高 ~2 倍 → 预算虚高 → 生成偏碎。
  改为只统计"停顿位置"的 `那个/这个`（后接标点或叠用），真实速率 5.8→3.2 /100 字。
- **发现 2（单位）**：给模型"每 100 字 X 次"它会当成增量，两版都超；改喂"整段总次数"（`scale_budget`）。
- **发现 3（可控性）**：重复是最难指挥的标记（prompt 里写"原样重复 2-3 遍"也只出 0.1–0.8/100 字，
  真实 1.2–1.7）。→ 加**闭环重写**：生成后数一遍，偏离容差 >50% 就带"实际 vs 目标"重写一次。
- **发现 4（过滤）**：embedding 的 0.55 阈值套到 n-gram Jaccard 上会丢掉 97% 合格样本；
  两者不同量纲，阈值必须分开（Jaccard 中位数 0.176，取 0.15）。
- **发现 5（评估）**：合成池小于 `(factor−1)×n_train` 时，2×/3× 会退化成同一个数，看起来像"平台期"；
  现在直接跳过并打印原因。88 条只能支撑 1.5×，要跑 2× 需 ≥190 条合成（约 320 条原始生成）。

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
| 环境（生成） | `/work/2026/guotianhang/venvs/gen`：基于 `rl-algo`（torch 2.15+cu132 / transformers 5.24，无 torchvision），另装 fla/einops/scikit-learn/pandas |
| 模型 | `/work/shared/plms/Qwen3.6` 可用；`Qwen2.5-7B` 是空壳；`Qwen2.5-Omni-7B` 在 Pytorch_for_LDBH 里 import 失败 |
| Git | 集群直连 GitHub **不稳**：`git fetch` 会挂起。可靠路径是在 **mu01** 上 `git fetch github main --depth=1` + `git reset --hard FETCH_HEAD`；还是失败就用 `git format-patch -1 --stdout \| ssh mu01 "git apply"` 传代码补丁 |
| 传输 | 大文件走网盘 `https://siat.dang.group/`，**不要 scp**（frp 24Mbps / 月 150G）；代码补丁可以走 ssh stdin |
| pip | 集群默认源不通，必须 `-i https://pypi.tuna.tsinghua.edu.cn/simple` |

---

## 8. 下一步（按优先级，含验收标准）

**P1 · Exp1 中文 + MoCA 分级（进行中）**
- [x] prompt 双语化 + MoCA 目标 + 禁诊断词
- [x] `calibrate_budget` 按 MoCA 分箱校准；标记口径修正（指示代词 ≠ 填充）
- [x] 闭环重写（偏离 >50% 带着差值再改一版），三版 A/B 对照（见 §5）
- [x] 过滤 → 评估跑通：v1 在 test 上 acc 0.704→0.732（RER +9.5%，McNemar p=0.63）
- [ ] **repetition 改成规则化注入**（从句边界复制实词），替代"求模型说重复"
- [ ] 补长度约束进 repair prompt（闭环后长度比掉到 0.81）
- [ ] 生成池扩到 ≥400 条（过滤后 ≥190），才能跑 2×/3×
- [ ] 倍数选择改用 MCC/AUC，并报告全部倍数而非单点
- **验收**：至少一个倍数在 val 上稳定优于 1.0×（跨 5 个抽样种子的均值±std），
  且 test 上 McNemar p<0.1 或 CI 不跨 0；报告里必须给出"合成 vs 真实"的 marker 率对照表。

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
