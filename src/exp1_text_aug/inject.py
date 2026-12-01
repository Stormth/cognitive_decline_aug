"""规则化标记注入：把"求模型照预算写"换成"按真实分布构造"。

为什么需要（README C12 / C16）：
prompt 给预算 + 闭环重写都推不动 repetition（v3 只到目标的 46%），
而 filler 又稳定超发 1.3–2.3 倍。既然模型不肯配合，就在生成后按分箱速率**构造性**补齐，
让"合成标记分布 ≈ 真实分布"成立到可以验收的程度。

这是一条**消融臂**，不是最终方法：
实测 filler/repetition 在 TJU-AD 上没有判别力（filler 甚至反向），
所以注入只能改变分布、不能提供信息。用它来判定
"分布对齐本身是否带来增益"——对齐了还没增益，就说明增益不来自标记。

注入原语（只做可测量、可核对的三类，**双向**对齐）：
- repetition 补：把两字实词的首字重复一次（"凳子"→"凳凳子"），等同于 ASR 逐字转写里的卡顿；
  只数单字连说，因为真实语料里这一类才随严重度上升（1.19→1.65/100 字），
  而"这个这个"那类属于有声停顿，已计入 filler。
- filler 补/删：在分句边界插入"嗯/呃"，或在超发时删掉纯拖延音。
- 短句合并：把相邻的两个短分句用"，"连起来。实测生成模型会靠"切碎句子"伪装受损
  （L2 合成 4.94/100 字 vs 真实 1.13，4.4 倍），这是新的伪影，只能靠合并抵消。

约束：只在差额上动，不超额；确定性（按 sample_id 播种）；已达标样本原样返回。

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


def _remove_filler(text, k, seed=0):
    """删掉 k 个纯拖延音（嗯/呃/啊 及其紧跟的逗号），从后往前删。"""
    pat = re.compile(r"(?:^|(?<=[，。！？；,.!?;\n]))(嗯+|呃+|啊+)[，,]?")
    hits = list(pat.finditer(text))
    if not hits:
        return text, 0
    # 均匀取，避免全删开头
    step = max(1, len(hits) // max(k, 1))
    chosen = hits[::step][:k]
    removed = 0
    for m in sorted(chosen, key=lambda x: x.start(), reverse=True):
        text = text[:m.start()] + text[m.end():]
        removed += 1
    return text, removed


def _merge_short(text, target, tol=0.5):
    """把相邻的两个短句用"，"连起来，直到短句数降到 target 附近。

    只在"两句都短（<10 字）"时合并，避免把正常长句也吞掉。
    这是对"模型靠切碎句子伪装受损"的抵消（实测 L2 合成 4.94 vs 真实 1.13 /100 字）。
    """
    merged = 0
    for _ in range(200):
        cur = extract_markers(text, "zh").get("short_sentence", 0)
        if cur <= target * (1 + tol):
            break
        # 一次合并至少让短句数掉 1：如果掉完会低于下界，就停手，避免从超发变成欠发
        if cur - 1 < max(1, target * (1 - tol)):
            break
        sents = re.split(r"(?<=[。！？])", text)
        sents = [s for s in sents if s]
        done = False
        for i in range(len(sents) - 1):
            a = sents[i].rstrip("。！？")
            b = sents[i + 1].rstrip("。！？")
            if len(a) < 10 and len(b) < 10:
                sents[i:i + 2] = [a + "，" + b + "。"]
                text = "".join(sents)
                merged += 1
                done = True
                break
        if not done:
            break
    return text, merged


def inject_one(text, target, lang="zh", seed=0, tol=0.5):
    """把 text 的 marker 分布对准 target（双向：补不足、削超发）。

    target: {"filler": n, "repetition": m, "short_sentence": j}（整段绝对次数）。
    返回 (新文本, 操作记录)。
    """
    if lang != "zh" or not text.strip():
        return text, {}
    log = Counter()
    out = text

    # ---- 1) filler 超发：先删（删完位置更干净，再谈补）
    tgt_fil = int(target.get("filler", 0))
    cur_fil = int(extract_markers(out, "zh").get("filler", 0))
    if tgt_fil and cur_fil > tgt_fil * (1 + tol):
        out, n = _remove_filler(out, cur_fil - tgt_fil, seed)
        log["filler_removed"] += n

    # ---- 2) repetition 不足：从后往前插，避免位置偏移
    tgt_rep = int(target.get("repetition", 0))
    cur_rep = int(extract_markers(out, "zh").get("repetition", 0))
    need_rep = max(0, tgt_rep - cur_rep)
    if need_rep:
        preferred, fallback = _content_positions(out)
        pos = preferred + fallback
        if pos:
            k = min(need_rep, len(pos))
            step = max(1, len(pos) // k)
            chosen = pos[::step][:k]
            for p in sorted(chosen, reverse=True):
                ch = out[p]
                out = out[:p] + ch + out[p:]
                log["repetition_added"] += 1

    # ---- 3) filler 不足：在分句起点插入
    tgt_fil = int(target.get("filler", 0))
    cur_fil = int(extract_markers(out, "zh").get("filler", 0))
    need_fil = max(0, tgt_fil - cur_fil)
    if need_fil:
        pos = _filler_positions(out)
        if pos:
            k = min(need_fil, len(pos))
            step = max(1, len(pos) // k)
            chosen = pos[::step][:k]
            for j, p in enumerate(sorted(chosen, reverse=True)):
                w = FILLER_WORDS[(seed + j) % len(FILLER_WORDS)]
                out = out[:p] + w + "，" + out[p:]
                log["filler_added"] += 1

    # ---- 4) 短句超发：合并（最后做，避免影响上面的位置索引）
    tgt_ss = int(target.get("short_sentence", 0))
    if tgt_ss:
        out, n = _merge_short(out, tgt_ss, tol)
        log["short_merged"] += n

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
        target = {k: round(rate.get(k, 0.0) * n / 100 * args.scale)
                  for k in ("filler", "repetition", "short_sentence")}
        new, log = inject_one(r["transcript"], target, lang="zh",
                              seed=_rng_for(r["sample_id"]), tol=args.tol)
        tot.update(log)
        out.append({**r, "transcript": new, "injected": log, "target_abs": target,
                    "len_ratio": round(len(new) / max(n, 1), 3)})
        tot["n"] += 1

    write_jsonl(out, args.out)
    before = marker_rates(rows, lang="zh")
    after = marker_rates(out, lang="zh")
    print(f"[out] {len(out)} 条 -> {args.out}")
    print("[rate/100字] 合成前 vs 合成后")
    for k in ("filler", "repetition", "short_sentence"):
        tgt = sum(real_rate[lv].get(k, 0.0) for lv in real_rate) / max(len(real_rate), 1)
        print(f"  {k:15} {before.get(k, 0):.2f} -> {after.get(k, 0):.2f}"
              f"   （真实各档均值 {tgt:.2f}）")
    print(f"[ops] {dict(tot)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tjuad_2_1")
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="注入目标缩放（1.0=完全对齐真实）")
    ap.add_argument("--tol", type=float, default=0.5, help="允许的相对偏差（0.5=±50% 内不动）")
    main(ap.parse_args())
