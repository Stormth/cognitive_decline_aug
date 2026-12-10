# 执行计划（2026-12-10 起）

> 状态：进行中。每完成一项就在这里打勾并写验收数字；研究结论仍以 `README.md §2` 为准。
> 原则：不重复跑 `README §2/§4` 已有数字；test 只评一次；主口径 = 全量 speaker 分组 CV + dup 对照 + 逐折配对 Wilcoxon。

## 战略

原假设（受控增广提升小样本认知分类）已被 8 文本臂 + 3 音频臂否掉（C18–C25, C35–C38）。
因此双轨推进：

- **A 轨（确定性高）**：把"为什么增广无效 / 语音认知信号在哪一层"做成测量与效度论文。
- **B 轨（有时间盒的正结果下注）**：只保留两个未被真正证伪的机制——H3 配对反事实训练、P3 四任务聚合。

---

## S0 · 收尾与准备（T0 ~ +1 周）

- [x] 原子臂用尺度无关判据补齐并重评（C59，2026-12-10）
- [ ] 结案提交：把当前未提交改动 + 本计划一起入库
- [ ] TJU-AD 授权：给 likai 发消息确认使用范围与署名（**发表硬依赖**，无人可代做，需用户执行）
- [x] VAD 口径打通到 `acoustic_report.py` 与 `train_audio.py`（含缓存键、文件名）
- [ ] 固定复现实验环境与种子（见 S4）

## S1 · 测量（+1 ~ +4 周）

### A1 · VAD 三口径对照（✅ 2026-12-10 完成，TJU-AD）
- 代码：`_vad(mode=relative|floor|absolute)`；`--vad-mode/--vad-db` 已接入两处入口。
- 跑：TJU-AD 2_1 三口径 → `outputs/exp0/acoustic_report_{rel,floor,abs}.json`
- 下游：`train_audio --audio-feat temporal --vad-mode ...` 二分类（官方 test 71）。
- 结果：显著特征 16/15/8；停顿族 12/13 方向一致、7/13 三口径全显著；核心 4 项三口径同向 p<.01。
  下游 AUC：relative .620 / floor .642 / absolute .687（单划分，不下结论）。
- 结论：**C1/C2 站得住，VAD 争议关闭**（C60）。
- [x] ADReSS 英文三口径复现：核心 5 项 5/5 同向（`vad_compare_adress.json`）
- [x] 用 absolute VAD 重跑 Exp2 三臂：trim 仍显著有害、extend/noise 中性 → **P2 结案（C62）**
  （`cv_abs_{trim,extend,noise}.log`）

### A2 · 改写幅度剂量-反应（✅ 2026-12-10 完成，C64）
- 目标：检验 C20 的"越保守越安全"是不是真因子。
- 设计：长度比 0.9/0.8/0.7/0.6 四档 × 75 条，同协议 CV；按**实际** len_ratio 而非名义值分析。
- **结果（factor 1.15，三点 0.80/0.68/0.59）**：二分类 ΔAUC −0.013(p=.014) / +0.005(p=.25) /
  −0.009(p=.008)；MoCA ΔMAE +0.049(p<.001) / +0.018(p=.11) / +0.031(p=.011)。
  单调性 Spearman |rho|=0.5（p=.67）→ **非单调**，0.68 反而是最不伤的点。
- 历史臂对照：相近实际长度比 0.78–0.94 下，v3 +0.007、pb −0.005、v1 −0.036、atom_j2 −0.024
  → 长度比不预测伤害；**内容/风格变化才是主因子**。
- 结论（C64）：C20 的"越保守越安全"被否证；论文里改写机制的解释要换成"内容/风格"而非"幅度"。
- 产物：`length_dose_response.json` / `length_dose_response_moca.json` / `fig_dose.*`。

### A3 · 跨数据集复现
- ADReSS（英，108 train）+ NCMMSC2021-AD（中）复现：marker 无判别力、增广无增益。
- 验收：同协议跑通，方向与 TJU-AD 一致；不一致则写成边界条件。
- **已核查（2026-12-10）**：`ncmmsc_ad` 的 `transcript` **399/399 全空**，`audio_path` 指向目录而非文件
  → 文本复现不可用，需先跑 ASR 或改用 audio_path 逐条修正。ADReSS 文本基线可复现
  （官方 test 48 人，二分类 AUC 0.9375，见本次 --no-save 试跑）。
- [x] **英文 marker 复现（C63）**：ADReSS 人工 CHAT 转录里 repetition/short_sentence 有信号，
  filler 仍无 → "marker 无效"取决于**转写管线**，不是语言；这是论文的关键边界条件。
- [ ] ADReSS 完整增广复现（需英文生成，成本高，优先级低于 A2/B1）。

## S2 · 正结果下注（有时间盒）


### B0 · 统一模型 benchmark（✅ 2026-12-11，C66/C67）
- 291 common speakers、同一 speaker 分组 5 折×5 重复，7 个臂一张表。
- 结果：TF-IDF AUC .642；BERT-zh 探针 .629；temporal .544；wav2vec2 .511；
  文本+音频融合 .570–.591；**四任务聚合 .725 / MCC .299（ΔAUC +.081, p<.001）**。
- 任务加权/声学融合：accuracy 到 .69（p<.001），AUC 不升（.698–.703, ns）。
- 结论：音频当前不提供增量；改进应落在多任务文本聚合。
- 产物：`benchmark_tjuad.json/.md`、`multitask_fusion_binary.json`。

### B1 · H3 配对反事实训练（4–6 周，8 周死线）
- 数据：现有 `label_preserved` / `label_switched` 最小对立对（`source_id` 可追溯）。
- 方法：成对/对比目标（pairwise ranking 或 contrastive），而不是"把合成样本加进训练集"。
- 验收：全量 CV ΔAUC 配对 p<0.05 且 3 个划分种子同向。**失败即停，不追加生成预算。**
- **首轮（2026-12-10，线性 RankSVM，TF-IDF）**：三种配对来源全部失败——
  synth-only AUC 0.494、real-anchored 0.516、all 0.505（基线 0.664，ΔAUC −0.15~−0.17，p<.001）。
  → 线性探针下"状态方向"不可迁移；若继续只值得试一次 BERT 级对比模型，否则按负结果收。
  产物：`outputs/exp1/cv_pair_atom_j_{synth,real,all}.json`。

### B2 · P3 四任务聚合（✅ 首轮正结果，C65）
- 同一被试 4 任务特征拼接 / 多任务学习，替代"加更多声学维度"。
- **已完成**：291 个 common speakers，3 个划分种子 × 5 折×5 重复：
  - `concat` ΔAUC +0.044~+0.051（p<.01）；`ensemble` ΔAUC +0.066~+0.072（p<.001），
    MCC 0.193→0.300。单任务 2_1 AUC 0.646。
  - MoCA：单任务 2_1 MAE 2.755/ρ.252；concat ΔMAE −0.123/Δρ +0.190；
    ensemble ΔMAE −0.102/Δρ +0.206（均 p<.001）。
  - 验收达标：ΔAUC 配对 p<0.05 且 3 个种子同向。
- 待补：任务加权 / 缺失任务鲁棒性 / 与声学特征融合；写成 P3 小节。
- 产物：`multitask_agg_binary{,_seed7,_seed2024}.json`。

## S3 · 成稿（+8 ~ +12 周）
- [ ] 论文骨架：动机 → 双轴解耦 → 负结果 + 测量 → 边界条件 → 复现包
- [ ] `REPRODUCE.md` 升级为"一键复现三张主表"（文本六臂 / 音频三臂 / 原子臂）
- [ ] 图表清单：剂量-反应曲线、VAD 三口径对照、原子覆盖信号、增广臂森林图

## 工程纪律
- 任何新结论：指向 `outputs/*.json` + 写进 `README §2`，并注明划分与样本量。
- 每个下注设 kill criteria；到点无显著增益就写负结果。
- 大文件/数据不 scp，走网盘；代码补丁走 git。

## 当前阻塞（需要用户）
1. **TJU-AD 授权**（likai）：发表前必须拿到书面许可。
2. 目标交付形态/截止时间：决定 S2 是否压缩、A3 是否降级为附录。
