"""标记体系 Atom-Marker-Severity-Task（备忘 10/12 节的可执行定义）。

Marker 分四族；同一份 schema 同时驱动文本生成与 TTS 的停顿/事件序列。
用途：
1. 从真实转录抽取 marker 分布（extract_markers）
2. 给 LLM 生成设"标记预算"（marker_budget_prompt）
3. 过滤时做 KS 分布匹配（ks_stat）
"""
from collections import Counter
import re

MARKER_FAMILIES = {
    "lexical": ["repetition", "filler", "vague_reference", "word_finding_fail"],
    "syntactic": ["short_sentence", "reduced_subordination", "grammar_error", "incomplete"],
    "discourse": ["topic_shift", "off_picture", "atom_loss", "self_repair_fail"],
    "temporal_proxy": ["pause_mark", "filled_pause_mark", "prolongation_mark"],
}

# ---------------------------------------------------------------- MoCA 分带
# 临床常用分带（教育年限 <12 年通常 +1 分校正）。这里只用于"目标严重度"的
# 粗粒度描述与分箱统计，**不用于临床诊断**。
BANDS = [
    (26, "正常", "cognitively normal", 0),
    (18, "轻度受损", "mild impairment", 1),
    (10, "中度受损", "moderate impairment", 2),
    (0, "重度受损", "severe impairment", 3),
]
LABEL_TO_LEVEL = {0: 0, 1: 1, 2: 3}


def moca_band(moca):
    """MoCA 分数 -> (中文名, 英文名, 等级 0-3)。None 返回 (None, None, None)。"""
    if moca is None:
        return None, None, None
    for lo, zh, en, lv in BANDS:
        if moca >= lo:
            return zh, en, lv
    return BANDS[-1][1], BANDS[-1][2], BANDS[-1][3]


def level_from_label(label):
    """只有三分类标签、没有 MoCA 时的退化映射（0 正常 / 1 MCI / 2 痴呆）。"""
    return LABEL_TO_LEVEL.get(int(label), 1)

# 中英双语表面形式（粗略正则，供初筛；正式研究需人工/临床审核）
FILLERS_EN = r"\b(um|uh|erm|er|ah|well|you know|I mean)\b"
# 中文填充词分两类，必须分开数：
#   core  : 嗯/呃/啊 —— 纯粹的拖延音
#   demon : 那个/这个 —— 只有出现在停顿位置（后面紧跟标点/省略号/再来一个"那个"）才算填充，
#           "这个孩子"里的"这个"是指示代词，不是不流畅
# 不分开数的后果：预算被系统性高估（实测真实语料虚高 ~60%），
# 模型按虚高预算插入，生成文本比真人更碎。
FILLER_CORE_ZH = r"(嗯+|呃+|啊+|哦+)"
FILLER_DEMON_ZH = r"(?:那个|这个)(?=[，。、…？！]|(?:那个|这个))"
FILLERS_ZH = FILLER_CORE_ZH + "|" + FILLER_DEMON_ZH
VAGUE_EN = r"\b(thing|stuff|something|that thing|over there)\b"
VAGUE_ZH = r"(那个东西|这个东西|什么的|之类的|那边)"
PAUSE_MARK = r"(\.\.\.|\.\s*\.|——|…|<pause>)"


def _count(pattern, text, flags=re.I):
    return len(re.findall(pattern, text, flags=flags))


def detect_lang(text):
    """按汉字占比判断语种：中文口语转录里常混英文词，用比例而不是"有没有"。

    阈值 0.15：ASR 中文转录中偶尔出现"CT""OK"等，但不会到 15%。
    """
    if not text:
        return "en"
    cjk = len(re.findall(r"[\u4e00-\u9fa5]", text))
    return "zh" if cjk / max(len(text), 1) >= 0.15 else "en"


def _zh_repeats(text):
    """中文重复：同一字连说。区分"叠词"与"卡顿"。

    "妈妈/爸爸/看看/慢慢"是正常词汇；"这这这这/我我"才是卡顿。
    规则：连续 ≥3 次一律算卡顿；连续 2 次时排除常用叠词字表。
    （这是代理指标，正式结论需人工核验。）
    """
    REDUP_OK = set("妈爸爷奶哥姐弟妹宝娃谢试看慢常渐刚稍仅偏恰悄默轻静淡微每各"
                   "天人们处星样点分秒年日月家户伯叔姨舅嫂婶公婆儿女孙甥侄")
    hits = 0
    for m in re.finditer(r"([\u4e00-\u9fa5])\1+", text):
        ch, run = m.group(1), len(m.group(0))
        if run >= 3:
            if ch not in "嗯呃啊哦噢呀哈":
                hits += 1
        elif ch not in REDUP_OK:
            hits += 1
    return hits


def extract_markers(text, lang=None):
    """从单条转录抽取 marker 计数（粗略版）。返回 dict[str, int]。"""
    if lang is None:
        lang = detect_lang(text)
    words = re.findall(r"\b\w+\b", text) if lang == "en" else list(re.sub(r"\s", "", text))
    nwords = max(len(words), 1)
    sentences = [s for s in re.split(r"[.!?。！？]", text) if s.strip()]
    fillers = FILLERS_EN if lang == "en" else FILLERS_ZH
    vague = VAGUE_EN if lang == "en" else VAGUE_ZH

    m = Counter()
    # lexical
    if lang == "en":
        repeated = re.findall(r"\b(\w+)\s+\1\b", text, flags=re.I)
        m["repetition"] = len(repeated)
    else:
        m["repetition"] = _zh_repeats(text)
    m["filler"] = _count(fillers, text)
    m["vague_reference"] = _count(vague, text)
    m["word_finding_fail"] = _count(r"\b(can't remember|forgot|what's it called)\b", text) + \
                             text.count("想不起来") + text.count("叫什么来着")
    # syntactic
    avg_len = nwords / max(len(sentences), 1)
    m["short_sentence"] = sum(1 for s in sentences if len(s.split()) < 5) if lang == "en" \
        else sum(1 for s in sentences if len(s) < 10)
    m["reduced_subordination"] = 1 if avg_len < 8 else 0
    m["grammar_error"] = 0  # 需外部工具/人工，保留接口
    m["incomplete"] = _count(r"\b(but|and|so|the)\s*[.!?]", text)
    # discourse
    m["topic_shift"] = 0  # 需 atom 对齐，保留接口
    m["off_picture"] = 0
    m["atom_loss"] = 0
    m["self_repair_fail"] = text.lower().count("no wait") + text.count("不对") + text.count("不是")
    # temporal proxy
    m["pause_mark"] = _count(PAUSE_MARK, text, flags=0)
    m["filled_pause_mark"] = m["filler"]
    m["prolongation_mark"] = _count(r"(\w{3,})", text) if False else 0
    m["_nwords"] = nwords
    return dict(m)


MARKER_KEYS = ["filler", "repetition", "vague_reference", "word_finding_fail",
               "self_repair_fail", "short_sentence", "pause_mark"]


def marker_rates(records, text_col="transcript", lang=None):
    """语料级 marker 速率：中文按每 100 字，英文按每 100 词。

    逐条先算"该条的长度归一流率"，再对语料取平均——避免长录音主导均值。
    """
    agg = Counter()
    n_rec = 0
    for r in records:
        txt = r.get(text_col) or ""
        if not txt.strip():
            continue
        lg = lang or detect_lang(txt)
        m = extract_markers(txt, lg)
        nw = max(m.pop("_nwords", 1), 1)
        for k, v in m.items():
            agg[k] += v / nw * 100
        n_rec += 1
    n = max(n_rec, 1)
    return {k: v / n for k, v in agg.items()}


def calibrate_budget(records, lang=None, keys=None, round_to=0.5, moca_col="moca",
                     label_col="label", min_group=5):
    """按 MoCA 分箱从真实语料估"标记预算"（每 100 字/词的次数）。

    为什么不用手写常数：不同语料的口语密度差一倍以上，手写预算会让
    生成文本要么全无标记、要么满屏"嗯"。用真实分箱均值做锚点，
    生成分布与真实分布才可比，过滤阶段的 KS 检验才有意义。

    返回 (budget_by_level, stats)。level 0-3 对应正常/轻度/中度/重度；
    某档样本不足 min_group 时退回全体均值。
    """
    keys = keys or MARKER_KEYS
    overall = marker_rates(records, lang=lang)
    groups = {0: [], 1: [], 2: [], 3: []}
    for r in records:
        if not (r.get("transcript") or "").strip():
            continue
        m = r.get(moca_col)
        if m is not None:
            lv = moca_band(float(m))[2]
        else:
            lv = level_from_label(r.get(label_col, 1))
        groups[lv].append(r)

    out, stats = {}, {}
    for lv, recs in groups.items():
        if len(recs) >= min_group:
            rates = marker_rates(recs, lang=lang)
            stats[lv] = len(recs)
        else:
            rates = overall
            stats[lv] = 0  # 0 表示该档样本不足、用了全局均值
        out[lv] = {k: (round(rates.get(k, 0.0) / round_to) * round_to) for k in keys}
    return out, stats


NAME_ZH = {"filler": "填充词(嗯/就是/这个)", "repetition": "重复(同一短语/字连说)",
           "vague_reference": "模糊指称(那个东西)", "word_finding_fail": "找词失败(想不起来/叫什么来着)",
           "self_repair_fail": "未完成的自我修正(不对/说错了)", "short_sentence": "短句/半截句",
           "pause_mark": "停顿标记(……)"}


def scale_budget(budget, n_chars, unit=100.0):
    """把"每 100 字速率"换算成"整段总次数"。

    给模型一个绝对次数比给速率更好执行：速率要被模型自己做乘除，
    实测它会当成"额外再加"，结果填充词超真实分布 1.6–2.2 倍。
    """
    k = max(n_chars, 1) / unit
    return {m: int(round(v * k)) for m, v in budget.items() if v and v > 0}


def marker_budget_prompt(budget, lang="en"):
    """把标记预算（绝对次数）转成 prompt 片段。"""
    items = [(k, v) for k, v in budget.items() if v and v > 0]
    if not items:
        return ""
    if lang == "en":
        return ("Include approximately the following amounts of discourse markers in the whole "
                "transcript: " + ", ".join(f"{v}x {k.replace('_', ' ')}" for k, v in items)
                + ". Count them as totals, not extra on top of the original.")
    return ("整段文本的标记总量约为：" +
            "；".join(f"{NAME_ZH.get(k, k)} {v} 次" for k, v in items) +
            "。这是总量，不要在此基础上再加。")


def ks_stat(rates_a, rates_b):
    """两个 marker 速率分布的 KS 统计量与 p 值（逐 marker 取最大差异）。"""
    from scipy.stats import ks_2samp
    keys = sorted(set(rates_a) & set(rates_b))
    if not keys:
        return 1.0, 0.0
    va = [rates_a[k] for k in keys]
    vb = [rates_b[k] for k in keys]
    res = ks_2samp(va, vb)
    return float(res.statistic), float(res.pvalue)
