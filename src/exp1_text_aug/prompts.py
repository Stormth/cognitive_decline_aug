"""CoTAM 三步法 + LSLP 反事实生成的 prompt 模板（中英双语、MoCA 分级目标）。

设计要点（对应备忘 10/12 节，2026-11-30 修订）：
1. **目标是 MoCA 分数，不是诊断标签**。标签只有 3 档、且与说话人混杂；
   用 MoCA 连续值可以把"认知严重度轴"做成有梯度的，才谈得上双轴解耦。
2. **行为锚定，不写诊断名**。prompt 里禁止出现"阿尔茨海默/痴呆/MCI"，
   否则生成文本会把这些词写进去，分类器直接抄标签（label leakage）。
3. **标记预算来自真实语料**（由 markers.calibrate_budget 按 MoCA 分箱算），
   不是拍脑袋常数，这样"分布对齐"才有可检验的对象。
4. **说话人恒常**：age/sex/edu 原样传入，只改认知风格，不改"是谁在说"。
"""
import json

from ..data.markers import BANDS, LABEL_TO_LEVEL, level_from_label, moca_band  # noqa: F401

SYS = {
    "zh": ("你是研究老年人自发性言语与认知衰退的语言学家。你的任务是可控改写："
           "保留说话人讲的全部事实内容，只调整表达层面的认知状态特征；"
           "不新增事实、不删事实、不夸张化、不漫画化，也不写任何诊断名词。"),
    "en": ("You are a linguist studying spontaneous speech and cognitive decline in older adults. "
           "You rewrite transcripts precisely, preserving every factual atom while controlling "
           "only the target cognitive state. Never caricature, never invent facts, "
           "and never mention any diagnosis."),
}

# ---------------------------------------------------------------- MoCA 分带
# BANDS / moca_band / level_from_label 定义在 src/data/markers.py（数据层知识），
# 这里只做导入，供 prompt 与生成脚本共用，避免两处阈值不一致。

# ---------------------------------------------------------------- 行为锚定
# 每一档只描述"可观察的言语行为"，不写诊断。这些描述来自 MCI/AD 话语研究的
# 常见发现：找词困难、模糊指称、重复、自我修正、信息量下降、话题漂移。
BEHAVIOR = {
    "zh": {
        0: ("找词顺畅，句子结构完整；偶有口语填充但很快回到主线；"
            "图中人物、动作、物品都能准确指称，信息量充足"),
        1: ("偶有找词困难与自我修正，细节描述比正常人少一些，"
            "但主线清楚、事实基本齐全"),
        2: ("明显找词困难与迂回表达，同一短语反复出现，句子变短、片段化，"
            "偶有离题"),
        3: ("频繁长停顿与填充，大量用模糊指称代替具体名词，"
            "部分事实说不出来（原子丢失），话题漂移，句子难以完整收尾"),
    },
    "en": {
        0: "fluent, well-formed sentences; occasional fillers but quickly back on track; precise reference to people, objects and actions",
        1: "occasional word-finding difficulty, some repetition and self-repair, fewer details, but the main line stays clear",
        2: "marked word-finding difficulty and circumlocution, repeated phrases, short fragmented sentences, many fillers to buy time, occasional topic drift",
        3: "frequent long pauses and fillers, vague reference instead of nouns, missing factual atoms, topic drift, sentences left unfinished",
    },
}

# 只有标签、没有 MoCA 时的退化映射（ADReSS 用 MMSE，另走 mmse 分支）
# LABEL_TO_LEVEL 与 level_from_label 来自 data/markers.py，此处不再重复定义。


# ---------------------------------------------------------------- 模板
COTAM_ZH = """任务：把下面这段老年人看图说话的口语转写，改写成“同一个人、同一张图、但认知状态不同”的版本。

第 1 步 事实原子：逐条列出原话中的事实（谁、在做什么、看到什么物体），不遗漏、不新增。
第 2 步 标记计划：说明为达到目标状态要增加/减少哪些不流畅标记，写清大致次数。
第 3 步 重写：按计划重写整段口语。

目标状态：
- MoCA {moca} 分（{band}）
- 言语表现：{behavior}
- {budget}
  （这是**整段的总量**，包含原话里已经有的标记，不是在此基础上额外添加）

硬约束：
1. 说话人不变：{speaker}，保持其用词习惯与口音感，不要换成另一个人
2. 事实完全一致：第 1 步的每一条事实都要出现在新文本里（除非目标状态是重度受损）
3. 长度 {lo}-{hi} 字（原话 {n} 字）
4. 简体中文口语：保留“嗯/就是/这个”等语气词，不要书面化，不要分点，不要加任何解释或标题
5. 不出现诊断词（“阿尔茨海默”“痴呆”“认知障碍”“MCI”“健忘症”），只靠语言表现体现状态
6. 重复要**原样重复**：同一个词或短语连说 2-3 遍（如“这个这个这个”“妈妈妈妈”），
   不要用同义词替换成"不像重复的重复"
7. 不夸张：不要每句话都用“嗯”开头，不要为凑数量堆砌标记；读起来要像一个真实的老人在说话
8. 不要靠"把句子切碎成短句"来伪造不流畅——碎片化只在目标为中/重度时自然出现

原话：
{source}

只输出 JSON：{{"atoms": ["..."], "plan": "...", "transcript": "..."}}"""

COTAM_EN = """Task: rewrite the transcript for the target cognitive state.

Step 1 - Attribute decomposition: list the factual atoms (what is said) and the current
discourse markers (how it is said) separately.
Step 2 - Flip plan: state exactly which markers to ADD/REMOVE to reach the target state
{target}{budget}, while keeping all factual atoms identical.
Step 3 - Reconstruction: write the final transcript applying the plan.

Hard constraints:
- Same speaker: {speaker}
- Never mention any diagnosis (Alzheimer's, dementia, MCI); convey the state only through language
- Keep the same language as the original transcript
- Do not caricature: no "um um um" stuffing

Original transcript: {source}

Return ONLY a JSON object:
{{"atoms": [...], "plan": "...", "transcript": "..."}}"""


def _num(x):
    """把 '72' / '72.0' / 72 统一成 int；拿不到就返回 None（绝不抛异常）。"""
    try:
        return int(float(str(x).strip()))
    except (TypeError, ValueError):
        return None


EDU_YEARS = [
    ("文盲", 0), ("未上学", 0), ("小学", 6), ("初中", 9), ("高中", 12), ("中专", 12),
    ("大专", 15), ("专科", 15), ("本科", 16), ("学士", 16), ("硕士", 19), ("博士", 22),
]


def edu_years(x):
    """教育年限：TJU-AD 里是"大学专科"这类文本，不是数字。"""
    n = _num(x)
    if n is not None:
        return n
    s = str(x or "")
    for k, v in EDU_YEARS:
        if k in s:
            return v
    return None


def describe_speaker(rec, lang="zh"):
    """把 age/sex/edu 拼成一句人设；缺字段就退化，不编造。"""
    age = _num(rec.get("age"))
    edu = edu_years(rec.get("edu"))
    sex_raw = str(rec.get("sex") or "")
    sex = {"M": "male", "F": "female"}.get(sex_raw.upper()[:1]) if sex_raw else None
    if lang == "zh":
        parts = []
        if age:
            parts.append(f"{age} 岁")
        if sex_raw:
            zh_sex = {"male": "男性", "female": "女性"}.get(sex) or \
                     {"男": "男性", "女": "女性"}.get(sex_raw.strip()[:1])
            parts.append(zh_sex or sex_raw)
        if edu is not None:
            parts.append(f"受教育 {edu} 年")
        return "、".join(parts) if parts else "一位中国老年人"
    parts = []
    if age:
        parts.append(f"{age} years old")
    if sex:
        parts.append(sex)
    if edu is not None:
        parts.append(f"{edu} years of education")
    return ", ".join(parts) if parts else "a Chinese older adult"


def _len_span(text, lang, ratio=None):
    n = len(text) if lang == "zh" else len(text.split())
    if ratio:  # A2 剂量-反应：把"改写幅度"变成可控变量（±10% 容差）
        return n, max(1, int(n * ratio * 0.9)), max(1, int(n * ratio * 1.1))
    return n, int(n * 0.8), int(n * 1.2)


def build_prompt(source, target, budget_str, use_cotam=True, lang="zh",
                 speaker="", moca=None, n_chars=None, len_ratio=None):
    """拼 prompt。

    target: 目标状态的短描述（如 "中度受损" / "moderate impairment"）；
            也可以传 dict {"moca": 12, "level": 2} 由本函数补全描述。
    """
    if isinstance(target, dict):
        moca = target.get("moca", moca)
        lv = target.get("level")
        if lv is None:
            lv = level_from_label(target.get("label", 1))
    else:
        lv = 1
        if moca is not None:
            lv = moca_band(moca)[2]

    zh_name, en_name, _ = moca_band(moca) if moca is not None else (None, None, lv)
    band = (zh_name if lang == "zh" else en_name) or target or ""
    behavior = BEHAVIOR[lang].get(lv, BEHAVIOR[lang][1])
    n, lo, hi = _len_span(source, lang, ratio=len_ratio)
    if lang == "zh":
        return COTAM_ZH.format(moca=("—" if moca is None else f"{moca:g}"), band=band,
                               behavior=behavior, budget=budget_str,
                               speaker=speaker or "同一位老人",
                               lo=lo, hi=hi, n=n, source=source)
    return COTAM_EN.format(target=f" ({band}; {behavior})", budget=budget_str,
                           speaker=speaker or "the same older adult", source=source)


def build_plain_prompt(source, target, budget_str, lang="zh", speaker=""):
    if lang == "zh":
        return (f"把下面这段老人说的话改写成「{target}」的表达方式，事实一条都不能变，"
                f"不要写诊断词，不要夸张。{budget_str}\n\n原话：{source}\n\n改写：")
    return (f"Rewrite the transcript as {target}. Keep every factual detail unchanged. "
            f"{budget_str}\n\nTranscript: {source}\n\nRewritten transcript:")


def parse_response(text):
    """从模型输出里抽 transcript 字段（兼容 ```json 包裹、前后多余文字）。"""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        obj = json.loads(text)
        return obj.get("transcript", text), obj
    except Exception:
        # 退化：从第一个 { 到最后一个 } 再试一次
        i, j = text.find("{"), text.rfind("}")
        if i >= 0 and j > i:
            try:
                obj = json.loads(text[i:j + 1])
                return obj.get("transcript", text), obj
            except Exception:
                pass
        return text, {}
