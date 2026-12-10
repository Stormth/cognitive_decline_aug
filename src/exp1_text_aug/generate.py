"""反事实文本生成：local(HF) 或 api(OpenAI 兼容)，目标为 MoCA 分级认知状态。

与 2026-11-29 版的关键差别：
1. 目标不再是"HC/MCI/AD 三选一"，而是 **MoCA 分数**（label 只作为兜底），
   这样才能在"认知严重度轴"上做梯度控制，而不是跳档。
2. 三种生成模式：
   - label_preserved  : 目标状态=原状态（只换表述，扩多样性）
   - label_switched   : 目标=相反类别（形成反事实最小对立对）
   - severity_graded  : 目标=原 MoCA − delta（模拟病程进展，梯度对）
3. 标记预算按 MoCA 分箱从**真实训练集**估（calibrate_budget），逐条写进 prompt
   并落盘，便于后续 KS 检验与消融。
4. 说话人属性（age/sex/edu）原样进 prompt，保持"同一个人"。

运行：
    python -m src.exp1_text_aug.generate --dry-run
    python -m src.exp1_text_aug.generate --dataset tjuad_2_1 --limit-per-target-class 50
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np

from ..common.config import load_exp, load_paths
from ..common.io import write_jsonl
from ..common.splits import resolve_official
from ..data.dataset import build_splits, load_records
from ..data.atoms import atom_hits, atom_prompt
from ..data.markers import calibrate_budget, marker_budget_prompt, scale_budget, detect_lang
from .prompts import (SYS, build_prompt, build_plain_prompt, parse_response,
                      describe_speaker, level_from_label, moca_band)

PROMPT_VERSION = "2026-11-30-zh-moca-v2"


# ------------------------------------------------------------------ 生成器
class LocalGenerator:
    """HF 本地推理。支持 batch，Qwen3.5/3.6 这类 ConditionalGeneration 架构自动识别。"""

    def __init__(self, model_name, max_new_tokens=220, temperature=0.8, top_p=0.95,
                 batch_size=4, thinking=False, dtype="bfloat16"):
        import torch
        from transformers import AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"     # 批量生成必须左填充，才能统一切掉 prompt
        cls = _resolve_model_class(model_name)
        self.model = cls.from_pretrained(model_name, dtype=dtype, device_map="auto")
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.batch_size = max(1, batch_size)
        self.thinking = thinking
        self._tmpl_kwargs = None

    def _template(self, msgs):
        if self._tmpl_kwargs is None:
            try:
                self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=self.thinking)
                self._tmpl_kwargs = {"enable_thinking": self.thinking}
            except Exception:
                self._tmpl_kwargs = {}
        return self.tok.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True, **self._tmpl_kwargs)

    def generate(self, prompts):
        outs = []
        for i in range(0, len(prompts), self.batch_size):
            chunk = prompts[i:i + self.batch_size]
            texts = [self._template([{"role": "system", "content": SYS["zh"]},
                                     {"role": "user", "content": p}]) for p in chunk]
            inp = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with self.torch.no_grad():
                out = self.model.generate(**inp, max_new_tokens=self.max_new_tokens,
                                          temperature=self.temperature, top_p=self.top_p,
                                          do_sample=True)
            gen = out[:, inp["input_ids"].shape[1]:]
            outs.extend(self.tok.batch_decode(gen, skip_special_tokens=True))
        return outs

    def __call__(self, prompt):
        return self.generate([prompt])[0]


def _resolve_model_class(model_name):
    """Qwen3.5/3.6 是 ConditionalGeneration（多模态），没有 ForCausalLM。"""
    from transformers import AutoConfig, AutoModelForCausalLM
    mt = AutoConfig.from_pretrained(model_name).model_type
    name = {
        "qwen3_5": "Qwen3_5ForConditionalGeneration",
        "qwen3_5_moe": "Qwen3_5MoeForConditionalGeneration",
        "qwen3_omni_moe": "Qwen3OmniMoeForConditionalGeneration",
    }.get(mt)
    if not name:
        return AutoModelForCausalLM
    import transformers
    return getattr(transformers, name, AutoModelForCausalLM)


class ApiGenerator:
    """OpenAI 兼容接口；需环境变量 OPENAI_API_KEY / OPENAI_BASE_URL。"""

    def __init__(self, model, max_new_tokens, temperature, top_p):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model
        self.kwargs = dict(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p)

    def __call__(self, prompt):
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": SYS["zh"]},
                      {"role": "user", "content": prompt}],
            **self.kwargs)
        return resp.choices[0].message.content

    def generate(self, prompts):
        return [self(p) for p in prompts]


class ToyGenerator:
    """dry-run：确定性伪改写，验证链路。"""

    def __init__(self):
        self.i = 0

    def __call__(self, prompt):
        self.i += 1
        obj = {"atoms": ["孩子", "罐子", "凳子"],
               "plan": "加入填充词与重复",
               "transcript": f"嗯……这个，这个孩子，就是，呃，站在那个，那个东西上，{self.i}。"}
        return json.dumps(obj, ensure_ascii=False)

    def generate(self, prompts):
        return [self(p) for p in prompts]


def get_generator(cfg, backend=None, batch_size=4, thinking=False):
    g = cfg["generation"]
    backend = backend or g.get("backend", "local")
    if backend == "local":
        return LocalGenerator(g["local_model"], g.get("max_new_tokens", 220),
                              g.get("temperature", 0.8), g.get("top_p", 0.95),
                              batch_size=batch_size, thinking=thinking)
    if backend == "api":
        return ApiGenerator(os.getenv("GEN_MODEL", "gpt-4o-mini"),
                            g.get("max_new_tokens", 220),
                            g.get("temperature", 0.8), g.get("top_p", 0.95))
    raise ValueError(f"未知 backend: {backend}")


# ------------------------------------------------------------------ 目标状态
def _clamp_moca(x):
    return float(min(30.0, max(5.0, x)))


def resolve_target(rec, mode, scheme, delta_moca, label_map):
    """返回 (target_level, target_moca, target_label)。

    scheme="moca"  用记录里的 MoCA 连续值；
    scheme="label" 只有标签时退化为分档（ADReSS 只有 MMSE，用 mmse 另算）。
    """
    label = int(rec.get("label", 0))
    moca = rec.get("moca")
    have_moca = moca is not None and scheme == "moca"

    if mode == "label_preserved":
        lv = moca_band(float(moca))[2] if have_moca else level_from_label(label)
        return lv, (float(moca) if have_moca else None), label

    if mode == "label_switched":
        if have_moca:
            if label == 0:                       # 正常 -> 受损（压到重度档）
                tgt = _clamp_moca(float(moca) - 14)
            else:                                 # 受损 -> 正常（抬到正常档）
                tgt = _clamp_moca(float(moca) + 12)
            lv = moca_band(tgt)[2]
            return lv, tgt, _label_from_moca(tgt, label_map)
        lv = 3 if label == 0 else 0
        return lv, None, (1 - label if label in (0, 1) else 0)

    if mode == "severity_graded":
        if have_moca:
            tgt = _clamp_moca(float(moca) - delta_moca)
            return moca_band(tgt)[2], tgt, _label_from_moca(tgt, label_map)
        lv = min(3, level_from_label(label) + 1)
        return lv, None, label

    raise ValueError(f"未知 mode: {mode}")


def _label_from_moca(moca, label_map):
    """MoCA -> 三分类标签。阈值取 label_map（默认 26/18，与 TJU-AD 单调对应）。"""
    normal, mci = label_map.get("normal", 26), label_map.get("mci", 18)
    if moca >= normal:
        return 0
    if moca >= mci:
        return 1
    return 2


# ------------------------------------------------------------------ 闭环控制
# 只在生成后可测量、且对判别真正重要的两个标记上做闭环：填充词、重复。
# 做法：数一遍实际次数，偏离预算超过容差就带着"实际 vs 目标"让它再改一版。
# 为什么需要：单靠 prompt 里的预算数字，模型执行得很不稳定（实测重复次数常年为 0）。
ENFORCE_KEYS = ("filler", "repetition")


def marker_deviation(text, abs_budget, lang, tol=0.5):
    """返回 {marker: (实际, 目标)}；在容差内返回空 dict。"""
    if not text or not abs_budget:
        return {}
    from ..data.markers import extract_markers
    m = extract_markers(text, lang)
    dev = {}
    for k in ENFORCE_KEYS:
        tgt = abs_budget.get(k, 0)
        if tgt <= 0:
            continue
        act = int(m.get(k, 0))
        if abs(act - tgt) / max(tgt, 1) > tol:
            dev[k] = (act, tgt)
    return dev


def _repair_prompt(base, prev_text, dev, lang):
    NAME = {"filler": "填充词（嗯/呃/啊，以及停顿位置的“这个/那个”）",
            "repetition": "原样重复（同一个词或短语连说 2-3 遍）"}
    lines = [f"{NAME.get(k, k)}：上一版 {a} 次，目标 {t} 次" for k, (a, t) in dev.items()]
    tail = ("\n\n---\n上一版输出：\n" + prev_text[:1500] +
            "\n\n这一版的标记数量不符合要求：\n- " + "\n- ".join(lines) +
            "\n\n请重写一遍：只调整这些标记的数量，事实原子、长度、说话人都不变；"
            "仍然不要出现诊断词，不要分点。只输出 JSON。")
    return base + tail


def _assemble(texts, meta, budgets, gen_cfg, args, stats):
    """把生成文本 + 元信息组装成落盘记录（可重复调用，用于分块写与重写后刷新）。"""
    stats.clear()
    out = []
    for text, (r, mode, lv, tmoca, tlabel, lg, abs_budget) in zip(texts, meta):
        # 分块落盘时 texts 里还有未生成的位置（空串），不能当成样本写出去，
        # 否则文件里混一半空 transcript，体检时长度比会假性塌到 0.25
        if not (text or "").strip():
            continue
        src_len = len(r["transcript"]) if lg == "zh" else len(r["transcript"].split())
        new_len = len(text) if lg == "zh" else len(text.split())
        ratio = new_len / max(src_len, 1)
        from ..data.markers import extract_markers
        m = extract_markers(text, lg) if text.strip() else {}
        out.append({
            "sample_id": f'{r["sample_id"]}#{mode}#{len(out):04d}',
            "speaker": r.get("speaker", r["sample_id"]),
            "label": tlabel,
            "transcript": text,
            "audio_path": None,
            "source_id": r["sample_id"],
            "mode": mode,
            "target_level": lv,
            "target_moca": tmoca,
            "source_moca": r.get("moca"),
            "lang": lg,
            "len_ratio": round(ratio, 3),
            "budget_rate": {} if getattr(args, "no_budget", False) else budgets[lv],
            "atom_keep": (getattr(args, "atom_keep_map", None) or {}).get(lv),
            "atoms_gen": atom_hits(text),
            "budget_total": abs_budget,
            "markers": {k: int(m.get(k, 0)) for k in ("filler", "repetition", "short_sentence")},
            "gen_model": (gen_cfg["local_model"] if args.backend in (None, "local")
                          else os.getenv("GEN_MODEL")),
            "arm": "no_budget" if getattr(args, "no_budget", False) else "prompt_budget",
            "prompt_version": PROMPT_VERSION,
        })
        stats["ok"] += 1
        if ratio < 0.4 or ratio > 2.5:
            stats["len_outlier"] += 1
    return out


# ------------------------------------------------------------------ 主流程
def main(args):
    cfg = load_exp("exp1_text_aug")
    paths = load_paths("local" if args.dry_run else None)
    gen_cfg = cfg["generation"]
    ds = args.dataset or cfg["dataset"]
    scheme = args.target_scheme or gen_cfg.get("target_scheme", "moca")
    modes = args.modes or gen_cfg["modes"]
    delta = args.delta_moca if args.delta_moca is not None else gen_cfg.get("delta_moca", 4)
    label_map = gen_cfg.get("label_from_moca", {"normal": 26, "mci": 18})
    lang = args.lang or gen_cfg.get("language", "auto")

    # ---- 取数（只用 train，测试集绝不能被生成污染）
    if args.dry_run:
        from ..common.io import make_toy_records
        train = make_toy_records(n=30, seed=42)
        val = []
    else:
        split_cfg = {"dataset": ds,
                     "split": {"seed": cfg["seed"], "val_frac": 0.2,
                               "official_split": gen_cfg.get("official_split")},
                     "speaker_col": "speaker"}
        recs = load_records(ds)
        off = resolve_official({"split": {}}, gen_cfg.get("official_split"), recs,
                              dataset=ds, data_root=paths["data_root"])
        if off:
            tr_idx, ev_idx, ev_name = off
            train = [recs[i] for i in tr_idx]
            val = [recs[i] for i in ev_idx]
            print(f"[split] 官方划分：train={len(train)} {ev_name}={len(val)}")
        else:
            parts = build_splits(split_cfg, dry_run=False)
            train, val = parts["train"], parts.get("val", [])

    train = [r for r in train if (r.get("transcript") or "").strip()]
    print(f"[data] dataset={ds} train={len(train)} val={len(val)} scheme={scheme}")

    # ---- 标记预算（真实语料分箱锚定）
    budgets = gen_cfg.get("budget_by_level")
    budget_stats = {}
    if not budgets or args.recalibrate_budget:
        budgets, budget_stats = calibrate_budget(train, lang=(None if lang == "auto" else lang))
        print(f"[budget] 由训练集估计：{ {k: v for k, v in budgets.items()} } stats={budget_stats}")

    # ---- 原子覆盖目标（决策 8：主控制轴）
    # 真实语料实测 norm 5.50 / imp 4.79，方向"受损更少"符合临床预期（C16）。
    atom_keep = {}
    if args.atom_keep:
        if args.atom_keep == "auto":
            from ..data.markers import moca_band as _band
            buckets = {}
            for r in train:
                if r.get("moca") is None or not (r.get("transcript") or "").strip():
                    continue
                buckets.setdefault(_band(float(r["moca"]))[2], []).append(
                    len(atom_hits(r["transcript"])))
            overall = np.mean([len(atom_hits(r["transcript"])) for r in train
                               if r.get("transcript")]) if train else 5.0
            for lv in range(4):
                v = buckets.get(lv, [])
                atom_keep[lv] = int(round(float(np.mean(v)))) if len(v) >= 5 else int(round(overall))
            print(f"[atom] 按分箱的原子覆盖目标：{atom_keep}")
        else:
            k = int(args.atom_keep)
            atom_keep = {lv: k for lv in range(4)}

    args.atom_keep_map = atom_keep if atom_keep else {}

    # ---- 采样：按目标类别均衡，限制每类条数
    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(len(train))
    per_class_cap = args.limit_per_target_class or 10 ** 9
    counts = Counter()

    gen = ToyGenerator() if args.dry_run else get_generator(
        cfg, backend=args.backend, batch_size=args.batch_size, thinking=args.thinking)

    pending = []   # (record, mode, target)
    for i in order:
        if all(counts[c] >= per_class_cap for c in (0, 1, 2)):
            break
        r = train[i]
        for mode in modes:
            lv, tmoca, tlabel = resolve_target(r, mode, scheme, delta, label_map)
            if counts[tlabel] >= per_class_cap:
                continue
            counts[tlabel] += 1
            pending.append((r, mode, lv, tmoca, tlabel))

    print(f"[plan] 待生成 {len(pending)} 条，目标类别分布 {dict(counts)}")

    # ---- 批量生成
    prompts, meta = [], []
    for r, mode, lv, tmoca, tlabel in pending:
        txt = r["transcript"]
        lg = detect_lang(txt) if lang == "auto" else lang
        n_chars = len(txt) if lg == "zh" else len(txt.split())
        # 给模型的是"整段总次数"（由每百字速率换算），不是速率本身
        abs_budget = {} if args.no_budget else scale_budget(budgets[lv], n_chars)
        budget_str = marker_budget_prompt(abs_budget, lang=lg)
        if atom_keep:
            a = atom_prompt(keep_k=atom_keep[lv], lang=lg)
            budget_str = (budget_str + "\n" + a) if budget_str else a
        spk = describe_speaker(r, lang=lg)
        p = build_prompt(txt, {"moca": tmoca, "level": lv} if scheme == "moca" else {"level": lv},
                         budget_str, use_cotam=gen_cfg.get("use_cotam", True),
                         lang=lg, speaker=spk, moca=tmoca,
                         len_ratio=getattr(args, "length_ratio", None))
        prompts.append(p)
        meta.append((r, mode, lv, tmoca, tlabel, lg, abs_budget))

    t0 = time.time()
    out, stats = [], Counter()
    texts = [""] * len(prompts)     # 先按位置存，便于闭环重写时回填
    suffix = "toy" if args.dry_run else ds
    if args.tag:
        suffix += "_" + args.tag
    out_path = paths["out_root"] / "exp1" / f"generated_{suffix}_{scheme}.jsonl"

    # 分块生成：每块结束就落盘一次，长任务中断不至于全丢，也方便边跑边看质量
    chunk = max(args.batch_size, args.chunk)
    for start in range(0, len(prompts), chunk):
        part = prompts[start:start + chunk]
        raw = gen.generate(part) if hasattr(gen, "generate") else [gen(p) for p in part]
        for j, resp in enumerate(raw):
            text, _ = parse_response(resp)
            texts[start + j] = text
        out = _assemble(texts, meta, budgets, gen_cfg, args, stats)
        write_jsonl(out, out_path)
        dt = time.time() - t0
        done = min(start + chunk, len(prompts))
        eta = dt / max(done, 1) * (len(prompts) - done) / 60
        print(f"[gen] {done}/{len(prompts)}  已用 {dt/60:.1f} min  预计剩余 {eta:.1f} min",
              flush=True)

    # ---- 闭环：标记数偏离预算超过 tol 的，带着"实际 vs 目标"再改一版
    if args.marker_retry > 0 and not args.dry_run:
        for rnd in range(args.marker_retry):
            bad = []
            for i, (r, mode, lv, tmoca, tlabel, lg, abs_budget) in enumerate(meta):
                dev = marker_deviation(texts[i], abs_budget, lg, args.marker_tol)
                if dev:
                    bad.append((i, dev))
            if not bad:
                print("[retry] 全部落在容差内，无需重写")
                break
            print(f"[retry] 第 {rnd+1} 轮：{len(bad)}/{len(prompts)} 条偏离容差，重写", flush=True)
            rep_prompts = []
            for i, dev in bad:
                rep_prompts.append(_repair_prompt(prompts[i], texts[i], dev, meta[i][5]))
            for s in range(0, len(rep_prompts), chunk):
                part = rep_prompts[s:s + chunk]
                raw = gen.generate(part) if hasattr(gen, "generate") else [gen(p) for p in part]
                for j, resp in enumerate(raw):
                    txt, _ = parse_response(resp)
                    if txt.strip():
                        texts[bad[s + j][0]] = txt
                print(f"[retry] {min(s+chunk, len(rep_prompts))}/{len(rep_prompts)}", flush=True)
            out = _assemble(texts, meta, budgets, gen_cfg, args, stats)
            write_jsonl(out, out_path)
        # 重写后再统计一次偏离
        still = sum(1 for i, m in enumerate(meta)
                    if marker_deviation(texts[i], m[6], m[5], args.marker_tol))
        stats["marker_off_after_retry"] = still
        print(f"[retry] 重写后仍偏离：{still}/{len(prompts)}")

    out = _assemble(texts, meta, budgets, gen_cfg, args, stats)
    write_jsonl(out, out_path)
    dt = time.time() - t0
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps({
        "dataset": ds, "scheme": scheme, "modes": modes, "delta_moca": delta,
        "prompt_version": PROMPT_VERSION, "n_generated": len(out),
        "target_class_counts": dict(counts), "quality": dict(stats),
        "budgets": {str(k): v for k, v in budgets.items()},
        "budget_source": "calibrated" if budget_stats else "config",
        "length_ratio": getattr(args, "length_ratio", None),
        "gen_model": gen_cfg.get("local_model"), "seconds": round(dt, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[out] {len(out)} 条 -> {out_path}")
    print(f"[quality] {dict(stats)}")
    lens = [o["len_ratio"] for o in out if o["len_ratio"] > 0]
    if lens:
        print(f"[len_ratio] mean={np.mean(lens):.2f} p10={np.percentile(lens,10):.2f} "
              f"p90={np.percentile(lens,90):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_text_aug.yaml")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--target-scheme", choices=["moca", "label"], default=None)
    ap.add_argument("--modes", nargs="+", default=None,
                    help="label_preserved / label_switched / severity_graded")
    ap.add_argument("--delta-moca", type=float, default=None)
    ap.add_argument("--limit-per-target-class", type=int, default=None)
    ap.add_argument("--lang", choices=["auto", "zh", "en"], default=None)
    ap.add_argument("--backend", choices=["local", "api"], default=None)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=20, help="每多少条落盘一次（默认 20）")
    ap.add_argument("--tag", default="", help="输出文件名后缀，用于 A/B 并存（如 v2）")
    ap.add_argument("--marker-retry", type=int, default=1, help="闭环重写轮数（0=关闭）")
    ap.add_argument("--marker-tol", type=float, default=0.5, help="标记数允许的相对偏差")
    ap.add_argument("--no-budget", action="store_true",
                    help="不给标记预算（消融对照臂：纯改写、不做 marker 控制）")
    ap.add_argument("--atom-keep", default=None,
                    help="原子覆盖控制：auto=按真实分箱均值，或给整数 K（只说清 K 个要素）")
    ap.add_argument("--length-ratio", type=float, default=None,
                    help="A2 剂量-反应：目标长度相对原话的比例（如 0.9/0.8/0.7），"
                         "prompt 里给 ±10%% 容差；默认沿用固定 0.8–1.2")
    ap.add_argument("--thinking", action="store_true", help="允许模型输出思维链（默认关闭）")
    ap.add_argument("--recalibrate-budget", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
