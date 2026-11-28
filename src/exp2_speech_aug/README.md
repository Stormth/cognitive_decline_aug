# Exp2/3 语音轨：接口占位（待 Phase 2 实现）

这里预留语音增广的入口，设计已定，等文本轨 baseline 跑通后填充：

## Exp2：认知条件 TTS（CoSTA-lite）
- 底座：F5-TTS + cognition embedding（ConvNeXt v2 + RoPE）
- 条件向量：`e_i = text_emb_i + age_emb + severity_emb + event_emb_i + speaker_emb`
- 入口脚本：`train_conditional_tts.py`（待写）
- 验收：合成语音在 WavLM 分类器上复现 CoSTA 式增益（ADReSS +4.16pp）

## Exp3：显式停顿/不流畅控制
- 底座：MAGIC-TTS 式 token 级 `(内容时长 d_i, 停顿 p_i)` + DisSpeech 式事件 token
- 标注：Stable-ts + MFA 交叉验证抽取 token 边界
- 入口脚本：`train_pause_control.py`（待写）
- 验收：C-MAE 显著下降、停顿相关性上升；每类 marker 单独消融

## 数据要求
- 每条记录需 `audio_path` 且音频可访问
- marker schema 复用 `src/data/markers.py`（同一份 schema 驱动文本与语音）

## 依赖补充
语音轨需要额外安装（见根目录 requirements.txt）：
```
pip install librosa soundfile torchaudio
```
模型权重较大，用大文件服务上传，不要走 frp scp。
