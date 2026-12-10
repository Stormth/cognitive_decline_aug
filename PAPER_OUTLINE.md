# 论文骨架（负结果 + 测量）

> **2026-12-10 更新**：本文第 5 节写的"八臂无增益"是在 **TF-IDF 探针**下得到的。
> 换成 BioBERT 微调后，同一批增广出现正增益（ADReSS +2.8pp / AUC p=0.002；ADReSSo +3.7pp），
> 但补上"复制基线"对照后两套数据结论相反。**写第 5 节前必须先读 README §2 的 C51–C58 与 §5 的 12-10 两条。**


> 状态：2026-12-10 起草。所有数字以 `README.md §2` 为准；本文件只定叙事与图表位。
> 目标形态：方法/测量型论文，卖点是**可复现的证伪 + 效度证据**，不是 SOTA。

## 暂定标题

**Measuring Before Augmenting: Negative Results on Synthetic Speech Augmentation
and a Positive Multi-Task Baseline for Cognitive Impairment Detection**

（中文备选：*先测量再增广：语音增广的受控负结果与多任务聚合的正面基线*）

## 一句话贡献

在 TJU-AD（中）与 ADReSS（英）上，用统一的 speaker 分组 CV + dup 对照 + 逐折配对检验，
系统否证"受控文本/声学增广能提升认知障碍分类"（9 文本臂 + 3 音频臂），
并给出两个正面/可复用结论：**同一被试的四任务聚合显著优于单任务**（ΔAUC +0.07），
以及**内容覆盖与停顿结构才是可测信号**（marker 的有效性取决于转写管线）。

---

## 1. Introduction
- 问题：MCI/AD 语音数据极小（ADReSS 108 train；TJU-AD 单任务 345），增广看似自然。
- 现状：TTS/LLM 增广报告正增益，但协议多为单次小测试集，未隔离"人/录音条件/样本数"。
- 本文：先建立**可证伪的测量协议**，再逐轴做受控增广；结论是负的，但边界清晰。
- 贡献列表（3 条）：
  1. 双轴解耦 + 原子覆盖控制 + 尺度无关过滤的增广框架；
  2. 8 个文本臂 + 3 个音频臂 × 2 目标的统一对照，全部无可靠增益；
  3. 效度测量：marker 反向/无信号（C15）、原子覆盖是主信号（C16）、停顿关联跨 VAD 稳健（C60）。

## 2. Related Work
- 语音认知障碍检测：ADReSS/ADReSSo、TJU-AD、NCMMSC。
- 语音增广：TTS、speed/pause perturbation、LLM 改写；报告增益的工作与协议差异。
- 效度与伪影：录音条件、VAD、说话人泄漏、小测试集方差。

## 3. Framework
- 图 1：真实语料 → 原子/marker 抽取 → 分箱锚定 → CoTAM 生成 → 校验/过滤 → 全量 CV。
- 三条协议铁律：speaker 分组、dup 对照、逐折配对 Wilcoxon。
- **过滤的尺度问题（C24/C59）**：词面相似度会让 atom 臂通过率变成臂的函数 → 改用原子集合 Jaccard。

## 4. What signal is actually there?（测量）
- 表 1：TJU-AD 上 marker 与 MoCA 的关联（filler d=−0.31 反向、repetition 无信号）。
- 表 2：原子覆盖 `n_atoms` 正常 5.50 vs 受损 4.79（d=−0.29, p=.010）。
- 图 2：VAD 三口径下核心停顿特征（中英各 5 项）方向一致。
- **边界条件（C63）**：ADReSS 人工 CHAT 里 repetition/short_sentence 有信号，TJU-AD ASR 里没有
  → "标记无效"是**转写管线**的性质，不是语言的性质（ASR 抹掉不流畅）。
- 结论句：**可测的是内容覆盖与停顿结构，不是表面不流畅度；而标记是否可测取决于转录方式。**

## 5. Text augmentation: eight arms, no gain
- 表 3：none/dup/para/para_inj/pb/pb_inj/v1/v3/atom 的 Δacc/ΔMCC/ΔAUC（二分类 + MoCA）。
- 关键数字：para ΔAUC −0.010（p=.024）；atom_j2 ΔAUC −0.024（p=.001）；v3 +0.007（p=.28，唯一正向但不显著）。
- 图 3：各臂 ΔAUC 森林图（按"改写幅度"排序，提示剂量效应）。
- 机制解释：伤害来自内容/风格漂移，不是样本量（dup 中性）。

## 6. Dose–response（A2，已完成，C64）
- 图 4：实际长度比 0.80/0.68/0.59 → ΔAUC/ΔMAE 曲线。
- 结果：**非单调**（ΔAUC −0.013 / +0.005 / −0.009；ΔMAE +0.049 / +0.018 / +0.031），
  Spearman |rho|=0.5, p=.67。
- 叙事：**"越保守越安全"不成立**；改写幅度不是主因子，内容/风格变化才是。
  这修正了 C20 的跨臂排序解释。

## 7. Audio augmentation: signal axis vs nuisance axis
- 表 4：trim/extend/noise × relative/absolute VAD 的 Δ。
- 关键数字：trim 在两种 VAD 下都显著有害（C35/C62）；noise 中性；extend 中性。
- 结论句：**标签保持不变的变换，只要动了信号轴就会掉点；动干扰轴则中性。**

## 8. Paired counterfactuals（H3 首轮）
- 表 5：synth-only / real-anchored / all 三种配对的 AUC（0.494/0.516/0.505 vs 0.664）。
- 解释：生成模型学到的"受损方向"与真实认知信号不对齐；这是"风格 vs 状态"混淆的直接证据。
- 诚实交代：线性 RankSVM 只是一阶检验；BERT 级对比模型留作 future work。

## 9. Multi-task aggregation works（正结果，C65）
- 数据：291 个被试同时有 4 个任务（自我介绍 + 3 个图片描述），标签/MoCA 一致。
- 表 6：单任务 vs concat vs ensemble（acc / MCC / AUC），3 个划分种子。
- 关键数字：单任务 AUC 0.646；concat 0.688–0.693（Δ+0.044~+0.051）；
  ensemble **0.708–0.715（Δ+0.066~+0.072, p<.001）**，MCC 0.193→0.300。
- MoCA 同向：单任务 MAE 2.755/ρ.252；concat ΔMAE −0.123/Δρ +0.190；
  ensemble ΔMAE **−0.102**/Δρ **+0.206**（p<.001）。
- 图 5：四种单任务 + concat + ensemble 的 AUC 柱状图（含误差）。
- **统一 benchmark（C66）**：同 291 speakers、同 CV 下，TF-IDF .642 / BERT-zh 探针 .629 /
  temporal .544 / wav2vec2 .511 / 文本+音频融合 .570–.591 / **四任务聚合 .725**。
  → 音频在当前特征下不提供增量；改进项是多任务文本聚合。
- **融合的边界（C67）**：任务加权/声学融合把 accuracy 提到 .69（p<.001），但 AUC 不升（ns）。
- 叙事：**同一被试的多个任务提供互补信号；这比合成更多文本更可靠。**
  与第 5–8 节的负结果形成对照，回答"小样本到底该怎么办"。

## 10. Discussion
- 为什么增广失败：小样本下分类器抓的是说话人/录音/风格捷径；生成增广改变的是这些 nuisance。
- 对领域的方法学建议：先做 dup 对照与全量 CV，再谈增益；报告过滤通过率。
- 临床数据与伦理：TJU-AD 使用范围、去标识、发表许可。

## 11. Limitations
- 中文临床单一来源；ADReSS 英文仅做音频/文本基线复现，未做完整增广复现。
- NCMMSC 转录全空，中文跨库复现需 ASR。
- 分类器限于 TF-IDF/SVM 与轻量探针；更大模型未系统扫描。

## 12. Reproducibility
- `REPRODUCE.md` + `outputs/*.json` + 固定 seed；三张主表一键复现。
- 代码结构：`src/exp1_text_aug`、`src/exp2_speech_aug`、`scripts/ablate_cv*.py`。

---

## 证据映射（写作用）

| 论点 | 证据 | 文件 |
|---|---|---|
| marker 无判别力 | C15 | `scripts/marker_signal.py` |
| 原子覆盖有效 | C16 | `src/data/atoms.py` |
| 停顿信号非 VAD 伪影 | C60 | `vad_compare_{tjuad,adress}.json` |
| 文本增广无增益/有害 | C18–C25, C59 | `cv_*.json` |
| 剂量-反应 | C20, A2 | `length_dose_response.json`（待） |
| 音频 trim 有害 | C35, C62 | `cv_abs_{trim,extend,noise}.log` |
| H3 方向不可迁移 | C61 | `cv_pair_atom_j_*.json` |
| 剂量-反应非单调 | C64 | `length_dose_response{,_moca}.json` |
| 四任务聚合有效 | C65 | `multitask_agg_binary*.json` |

## 投稿策略
- 若 A2 单调 → 主投测量/方法 track（INTERSPEECH、ACII、nlp4health）。
- 若 B1 的 BERT 变体能翻正 → 改写成"配对反事实训练"方法论文。
- 否则按"负结果 + 协议"投，附完整复现包。
