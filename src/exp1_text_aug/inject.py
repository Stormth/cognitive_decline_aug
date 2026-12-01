"""规则化标记注入：把"求模型照预算写"换成"按真实分布构造"。

为什么需要（README C12 / C16）：
prompt 给预算 + 闭环重写都推不动 repetition（v3 只到目标的 46%），
而 filler 又稳定超发 1.3–2.3 倍。既然模型不肯配合，就在生成后按分箱速率**构造性**补齐，
让"合成标记分布 ≈ 真实分布"成立到可以验收的程度。

这是一条**消融臂**，不是最终方法：
实测 filler/repetition 在 TJU-AD 上没有判别力（filler 甚至反向），
所以注入只能改变分布、不能提供信息。用它来判定
"分布对齐本身是否带来增益"——对齐了还没增益，就说明增益不来自标记。

注入原语（只做可测量、可核对的两类）：
- repetition：把两字实词的首字重复一次（"凳子"→"凳凳子"），等同于 ASR 逐字转写里的卡顿；
  只数单字连说，因为真实语料里这一类才随严重度上升（1.19→1.65/100 字），
  而"这个这个"那类属于有声停顿，已计入 filler。
- filler：在分句边界插入"嗯/呃"，避开已有填充词的位置。

约束：只在差额上补，不超额；确定性（按 sample_id 播种）；已达标样本原样返回。

运行：
    python -m src.exp1_text_aug.inject --dataset tjuad_2_1 \
        --gen outputs/exp1/generated_tjuad_2_1_para_moca.jsonl \
        --out outputs/exp1/injected_para.jsonl
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ..common.io import read_jsonl, write_jsonl
from ..data.markers import extract_markers, moca_band, marker_rates

CJK = re.compile(r"[\u4e00-\u9fa5]")
CLAUSE = re.compile(r"[^，。！？；,.!?;\n]+")
FILLER_WORDS = ("嗯", "呃", "啊")
# 常见虚词/代词，不适合做"卡顿重复"的落点（重复它们会读起来像语法错误而非卡顿）
STOP_BIGRAMS = set("""
一个 这个 那个 就是 我们 他们 你们 自己 什么 怎么 因为 所以 但是 然后 现在 时候
可以 应该 可能 已经 还是 就是 如果 虽然 而且 并且 于是 这样 那样 这里 那里
""".split())
REDUP_OK = set("妈爸爷奶哥姐弟妹宝娃谢试看慢常渐刚稍仅偏恰悄默轻静淡微每各"
               "天人们处星样点分秒年日月家户伯叔姨舅嫂婶公婆儿女孙甥侄")
# 优先在这些"实词首字"上做卡顿重复：读起来像 ASR 逐字转写，不像语法错误。
# 没有词性标注，用图片描述域的高频名词/动词字兜住大部分情况。
CONTENT_CHARS = set("凳妈孩饼水盘碗窗姐弟兄妹墙柜站擦洗倒摔罐糖婆妇桌椅饭菜茶壶门"
                    "房间楼台奶瓶勺锅刀叉巾布纸袋衣鞋手脚头发")


def _rng_for(sample_id, salt=""):
    h = hashlib.md5(f"{sample_id}|{salt}".encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def _pick(rng_state, n):
    return (rng_state >> 8) % max(n, 1)


def _content_positions(text):
    """返回 (preferred, fallback)：可用作卡顿重复的落点下标。

    preferred: 两字实词且首字在 CONTENT_CHARS 里（更像真卡顿）
    fallback : 两字实词但首字不在表里（仍排除虚词/代词与正常叠词字）
    """
    preferred, fallback = [], []
    for m in CLAUSE.finditer(text):
        seg, base = m.group(0), m.start()
        for i in range(len(seg) - 1):
            bg = seg[i:i + 2]
            if not all(CJK.match(c) for c in bg):
                continue
            if bg in STOP_BIGRAMS or bg[0] in REDUP_OK:
                continue
            (preferred if bg[0] in CONTENT_CHARS else fallback).append(base + i)
    return preferred, fallback


def _filler_positions(text):
    """可插入填充词的位置：分句起点（且该处尚无填充词）。"""
    out = []
    for m in CLAUSE.finditer(text):
        i = m.start()
        seg = m.group(0).lstrip(" “\"'")
        if not seg:
            continue
        if seg[0] in FILLER_WORDS:
            continue
        out.append(i)
    return out


def inject_one(text, target, lang="zh", seed=0):
    """按 target={"filler":n,"repetition":m} 补足差额，返回 (新文本, 注入记录)。"""
    if lang != "zh" or not text.strip():
        return text, {}
    cur = extract_markers(text, "zh")
    need_rep = max(0, int(target.get("repetition", 0)) - int(cur.get("repetition", 0)))
    need_fil = max(0, int(target.get("filler", 0)) - int(cur.get("filler", 0)))
    log = Counter()
    out = text

    # ---- repetition：从后往前插，避免位置偏移
    if need_rep:
        preferred, fallback = _content_positions(out)
        pos = preferred + fallback
        if pos:
            k = min(need_rep, len(pos))
            # 均匀取样，避免全挤在开头
            step = max(1, len(pos) // k)
            chosen = pos[::step][:k]
            for p in sorted(chosen, reverse=True):
                ch = out[p]
                out = out[:p] + ch + out[p:]
                log["repetition"] += 1

    # ---- filler：在分句起点插入"嗯，"/"呃，"
    if need_fil:
        pos = _filler_positions(out)
        if pos:
            k = min(need_fil, len(pos))
            step = max(1, len(pos) // k)
            chosen = pos[::step][:k]
            for j, p in enumerate(sorted(chosen, reverse=True)):
                w = FILLER_WORDS[(seed + j) % len(FILLER_WORDS)]
                out = out[:p] + w + "，" + out[p:]
                log["filler"] += 1

    return out, dict(log)


def main(args):
    from ..data.dataset import load_records

    recs = [r for r in load_records(args.dataset) if (r.get("transcript") or "").strip()]
    # 真实分箱速率（按 MoCA 带），作为注入目标
    bands = {}
    for r in recs:
        if r.get("moca") is None:
            continue
        bands.setdefault(moca_band(float(r["moca"]))[2], []).append(r)
    real_rate = {lv: marker_rates(rs, lang="zh") for lv, rs in bands.items()}
    print("[target/100字] " + "  ".join(
        f"L{lv}: filler {real_rate[lv]['filler']:.2f} rep {real_rate[lv]['repetition']:.2f}"
        for lv in sorted(real_rate)))

    rows = read_jsonl(args.gen)
    out, tot = [], Counter()
    for r in rows:
        if not (r.get("transcript") or "").strip():
            continue
        lv = r.get("target_level")
        if lv is None:
            tm = r.get("target_moca")
            lv = moca_band(float(tm))[2] if tm is not None else 1
        rate = real_rate.get(lv, real_rate[sorted(real_rate)[0]])
        n = len(r["transcript"])
        target = {k: round(rate[k] * n / 100 * args.scale)
                  for k in ("filler", "repetition")}
        new, log = inject_one(r["transcript"], target, lang="zh",
                              seed=_rng_for(r["sample_id"]))
        tot.update(log)
        out.append({**r, "transcript": new, "injected": log, "target_abs": target,
                    "len_ratio": round(len(new) / max(n, 1), 3)})
        tot["n"] += 1

    write_jsonl(out, args.out)
    before = marker_rates(rows, lang="zh")
    after = marker_rates(out, lang="zh")
    print(f"[out] {len(out)} 条 -> {args.out}")
    print("[rate/100字] 合成前 vs 合成后")
    for k in ("filler", "repetition"):
        tgt = sum(real_rate[lv][k] for lv in real_rate) / max(len(real_rate), 1)
        print(f"  {k:11} {before[k]:.2f} -> {after[k]:.2f}   （真实均值 {tgt:.2f}）")
    print(f"[injected] {dict(tot)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="注入目标缩放（1.0=完全对齐真实）")
    main(ap.parse_args())
