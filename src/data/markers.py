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

# 中英双语表面形式（粗略正则，供初筛；正式研究需人工/临床审核）
FILLERS_EN = r"\b(um|uh|erm|er|ah|well|you know|I mean)\b"
FILLERS_ZH = r"(嗯|啊|呃|那个|这个|就是|然后)"
VAGUE_EN = r"\b(thing|stuff|something|that thing|over there)\b"
VAGUE_ZH = r"(那个东西|这个东西|什么的|之类的|那边)"
PAUSE_MARK = r"(\.\.\.|\.\s*\.|——|…|<pause>)"


def _count(pattern, text, flags=re.I):
    return len(re.findall(pattern, text, flags=flags))


def extract_markers(text, lang="en"):
    """从单条转录抽取 marker 计数（粗略版）。返回 dict[str, int]。"""
    words = re.findall(r"\b\w+\b", text) if lang == "en" else list(re.sub(r"\s", "", text))
    nwords = max(len(words), 1)
    sentences = [s for s in re.split(r"[.!?。！？]", text) if s.strip()]
    fillers = FILLERS_EN if lang == "en" else FILLERS_ZH
    vague = VAGUE_EN if lang == "en" else VAGUE_ZH

    m = Counter()
    # lexical
    repeated = re.findall(r"\b(\w+)\s+\1\b", text, flags=re.I) if lang == "en" else []
    m["repetition"] = len(repeated)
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


def marker_rates(records, text_col="transcript", lang="en"):
    """聚合语料的 marker 每百词速率，用于分布匹配。"""
    agg = Counter()
    for r in records:
        m = extract_markers(r[text_col], lang)
        nw = m.pop("_nwords", 1)
        for k, v in m.items():
            agg[k] += v / nw * 100
    n = max(len(records), 1)
    return {k: v / n for k, v in agg.items()}


def marker_budget_prompt(budget, lang="en"):
    """把标记预算转成 prompt 片段。"""
    if lang == "en":
        return ("Include approximately the following discourse markers per 100 words: "
                + ", ".join(f"{v}×{k.replace('_',' ')}" for k, v in budget.items())
                + ". Do not exaggerate or caricature.")
    return ("每 100 词大约包含以下标记：" +
            "，".join(f"{v} 次{k}" for k, v in budget.items()) + "。不要夸张或卡通化。")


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
