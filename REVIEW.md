# 明日验收清单（2026-12-11）

> 目标：把“复现现有模型 → 同一基线对比 → 改进”这条线补齐，并把并行协作者的代码合回主线。

## 一、今天完成了什么

1. **代码 reconciliation**：GitHub main（协作者的 14061c8）缺少我们的 VAD 管线；
   已补回 `acoustic_report.py` / `train_audio.py` / `ablate_cv_audio.py` / `REPRODUCE.md`，
   并把集群侧编号对齐为 **C59–C65**（README 的编号）。
2. **统一模型 benchmark（C66）**：291 个 common speakers、同一 speaker 分组 5 折×5 重复。
3. **任务加权 + 声学融合（C67）**：嵌套 CV stacking。
4. 文档：README（C66/C67 + 决策日志 + §4 benchmark 表）、PLAN、PAPER_OUTLINE、REPRODUCE、本文件。

## 二、核心数字（验收看这张）

| 模型 | acc | MCC | AUC |
|---|---|---|---|
| TF-IDF + LinearSVC | 0.657 | 0.159 | 0.642 |
| bert-base-chinese 冻结探针 | 0.581 | 0.179 | 0.629 |
| 61 维时序（temporal） | 0.509 | 0.024 | 0.544 |
| wav2vec2-base mean+std | 0.505 | 0.008 | 0.511 |
| TF-IDF + temporal 融合 | 0.551 | 0.119 | 0.591 |
| TF-IDF + wav2vec2 融合 | 0.548 | 0.098 | 0.570 |
| **四任务聚合（P3 ensemble）** | **0.641** | **0.299** | **0.725** |

- 三种子（42/7/2024）范围：TF-IDF .637–.642；BERT-zh .629–.648；temporal .544–.560；
  wav2vec2 .511–.529；融合 .567–.606；**四任务聚合 .719–.725**。
- 四任务聚合 vs TF-IDF：ΔAUC **+0.081~+0.087（全部 p<.001）**、ΔMCC +0.14~+0.18。
- 任务加权/声学融合：accuracy 可到 0.692–0.693（p<.001），AUC 不升（0.698–0.703, ns）。
- 结论：**音频在当前特征下不提供增量；改进点在多任务文本聚合。**

## 三、怎么验证（建议按顺序跑）

```bash
cd /work/2026/guotianhang/cognitive_decline_aug
source scripts/cluster_env.sh

# 1) 代码完整性 / 冒烟
bash scripts/smoke_test.sh

# 2) 统一 benchmark（会复用缓存；首次要算 BERT embedding，约 1 分钟）
CUDA_VISIBLE_DEVICES=2,3 python -m scripts.benchmark_models \
    --dataset tjuad_2_1 --target binary \
    --out outputs/exp0/benchmark_tjuad.json

# 3) 任务加权 + 声学融合（嵌套 CV，约 5–10 分钟）
python -m scripts.multitask_fusion --target binary \
    --out outputs/exp0/multitask_fusion_binary.json

# 4) 主图（可选）
python -m scripts.plot_main_figures
```

预期：
- `outputs/exp0/benchmark_tjuad.md` 出现上面那张表；
- `p3_ensemble` AUC ≈ 0.72–0.73（三种子），且配对 p<.001；
- `multitask_fusion_binary.json` 里 `text_equal` AUC ≈ .715，`text_stack`/`fusion` accuracy ≈ .69。

## 四、关键文件

- 代码：`scripts/benchmark_models.py`、`scripts/multitask_fusion.py`
- 结果：`outputs/exp0/benchmark_tjuad.{json,md}`、`outputs/exp0/multitask_fusion_binary.json`
- 结论：`README.md` 的 C66/C67 与 §4 benchmark 表
- 计划：`PLAN.md`（B0/B1/B2）

## 五、还没做 / 需要你拍板

1. **BERT 微调**：当前只是冻结均值探针（AUC .629）；若要做“复现现有模型”的完整版，
   下一步是中文 BERT 微调（`scripts/finetune_text.py` 可改中文），预计能到 .66–.68。
2. **音频表征**：wav2vec2-base mean+std 在 TJU-AD 上只有 .511；要提升需要换 WavLM/HuBERT
   或做文本-音频对齐，不是简单融合。
3. **TJU-AD 发表授权**：仍需你联系 `likai` 确认使用范围与署名（发表硬门槛）。
4. **并行协作者**：英文 LSLP/DECT 线正在做 5 折 CV × 8 种子（LSLP vs dup）；
   我们的中文线与它互补，代码已合回同一 main。

## 六、当前 git 状态

- main HEAD：`b02f686`（已合并协作者最新 `c9f5fab`）；工作区除协作者的 `scripts/build_controls.py` 外干净。
- **GitHub 已推送**：remote 改为 SSH（`git@github.com:Stormth/...`），已 push 到 `main`（`c9f5fab..b9665cd`）。
  凭据用的是本机已注册的 `~/.ssh/id_ed25519`；换机器时把公钥加到 GitHub Settings → SSH keys 即可。
