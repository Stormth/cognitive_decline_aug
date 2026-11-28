"""CoTAM 三步法 + LSLP 反事实生成的 prompt 模板。

CoTAM: 属性分解 -> 翻转计划 -> 句子重建（比"请模仿 AD 患者"稳定得多）
LSLP:  label-preserved（同标签换表述）/ label-switched（同 atom 换认知风格）
"""
import json

SYS = ("You are a linguist studying cognitive decline in spontaneous speech. "
       "You rewrite transcripts precisely, preserving factual content while controlling "
       "only the target cognitive style. Never caricature or invent new facts.")

COTAM_TEMPLATE = """Task: rewrite the transcript for the target cognitive state.

Step 1 - Attribute decomposition: list the factual atoms (what is said) and the current
discourse markers (how it is said) separately.
Step 2 - Flip plan: state exactly which markers to ADD/REMOVE to reach the target state
{target}{budget}, while keeping all factual atoms identical.
Step 3 - Reconstruction: write the final transcript applying the plan.

Original transcript: {source}

Return ONLY a JSON object:
{{"atoms": [...], "plan": "...", "transcript": "..."}}"""

STYLE = {
    "HC": "cognitively healthy older adult: fluent, well-formed, few hesitations",
    "MCI": "mild cognitive impairment: mild word-finding difficulty, some repetition and fillers",
    "AD": "Alzheimer's disease: marked word-finding difficulty, frequent pauses, repetition, vague references, topic drift",
}


def build_prompt(source, target, budget_str, use_cotam=True):
    tgt = STYLE.get(target, target)
    if use_cotam:
        return COTAM_TEMPLATE.format(target=tgt, budget=budget_str, source=source)
    return (f"Rewrite the transcript as {tgt}. Keep every factual detail unchanged. "
            f"{budget_str}\n\nTranscript: {source}\n\nRewritten transcript:")


def parse_response(text):
    """从模型输出里抽 transcript 字段（兼容是否包 ```json）。"""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        obj = json.loads(text)
        return obj.get("transcript", text), obj
    except Exception:
        return text, {}
