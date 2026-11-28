"""反事实文本生成：local(HF) 或 api(OpenAI 兼容)。

运行：
    python -m src.exp1_text_aug.generate --dry-run
    python -m src.exp1_text_aug.generate --config configs/exp1_text_aug.yaml
"""
import argparse
import os
import json
import numpy as np

from ..common.config import load_exp
from ..common.io import read_jsonl, write_jsonl
from ..data.dataset import build_splits
from ..data.markers import marker_budget_prompt
from .prompts import SYS, build_prompt, parse_response


class LocalGenerator:
    def __init__(self, model_name, max_new_tokens, temperature, top_p):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, device_map="auto")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

    def __call__(self, prompt):
        import torch
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.tok([text], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      temperature=self.temperature, top_p=self.top_p,
                                      do_sample=True)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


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
            messages=[{"role": "system", "content": SYS}, {"role": "user", "content": prompt}],
            **self.kwargs)
        return resp.choices[0].message.content


class ToyGenerator:
    """dry-run：确定性伪改写，验证链路。"""
    def __init__(self):
        self.i = 0

    def __call__(self, prompt):
        self.i += 1
        obj = {"atoms": ["boy", "cookie", "jar"],
               "plan": "add fillers and repetition",
               "transcript": f"um the the boy uh is taking the cookie, you know, {self.i}"}
        return json.dumps(obj)


def get_generator(cfg):
    g = cfg["generation"]
    if g["backend"] == "local":
        return LocalGenerator(g["local_model"], g["max_new_tokens"],
                              g["temperature"], g["top_p"])
    if g["backend"] == "api":
        return ApiGenerator(os.getenv("GEN_MODEL", "gpt-4o-mini"),
                            g["max_new_tokens"], g["temperature"], g["top_p"])
    raise ValueError(f"未知 backend: {g['backend']}")


def target_for(mode, label, severity):
    if mode == "label_preserved":
        return severity[label] if isinstance(label, int) else str(label)
    # label_switched：换到另一类
    idx = 0 if label == 1 else 1
    return severity[idx]


def main(args):
    cfg = load_exp("exp1_text_aug")
    parts = build_splits({"dataset": cfg["dataset"],
                          "split": {"seed": cfg["seed"], "val_frac": 0.2, "official_split": None},
                          "speaker_col": "speaker"}, dry_run=args.dry_run)
    train = parts["train"]
    gen = ToyGenerator() if args.dry_run else get_generator(cfg)
    budget_str = marker_budget_prompt(cfg["prompt"]["marker_budget_per_100w"], lang="en")
    severity = cfg["generation"]["severity_buckets"]
    factor = cfg["generation"]["aug_factor"]
    n_per = max(1, int(round(factor - 1)))

    out = []
    for r in train:
        out.append(r)  # 保留原样本
        for mode in cfg["generation"]["modes"]:
            for _ in range(n_per):
                target = target_for(mode, r["label"], severity)
                prompt = build_prompt(r["transcript"], target, budget_str,
                                      cfg["prompt"]["use_cotam"])
                text, meta = parse_response(gen(prompt))
                out.append({
                    "sample_id": r["sample_id"] + f"_aug_{mode}_{_}",
                    "speaker": r["speaker"],
                    "label": r["label"] if mode == "label_preserved" else (1 - r["label"]),
                    "transcript": text,
                    "audio_path": None,
                    "source_id": r["sample_id"],
                    "mode": mode,
                    "target_style": target,
                    "meta": meta,
                })
    from ..common.config import load_paths
    paths = load_paths("local" if args.dry_run else None)
    out_path = paths["out_root"] / "exp1" / f"generated_{'toy' if args.dry_run else 'real'}.jsonl"
    write_jsonl(out, out_path)
    print(f"生成 {len(out)} 条（原 {len(train)} + 增广 {len(out)-len(train)}）-> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_text_aug.yaml")
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
