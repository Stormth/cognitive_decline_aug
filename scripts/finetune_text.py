"""文本分类微调探针（BioBERT / BERT），用于 DECT 这类工作的忠实复现。

为什么必须有它：我们之前的文本结论全部建立在 TF-IDF + 线性分类器上，
而 DECT（2025）报告的是 BioBERT 微调：基线 80.95 → 90.48（+9.5pp）。
两者对"增广是否有效"的敏感度完全不同——线性探针在 50k 维稀疏特征上几乎不欠拟合，
而微调一个小 Transformer 在 166 条样本上是明显欠拟合的。
**所以"增广有没有用"必须在同一个探针里问，否则结论不可比。**

协议（与我们的其他实验一致）：
- 只用官方 train 训练；test 只评一次；可选注入增广池（只允许来自 train 说话人）
- 多 seed（默认 3）报告 mean±std；分类指标 acc / macro-F1 / MCC / AUC
- 类别不均衡用 class weight 处理（ADReSSo 87:79 基本均衡，ADReSS 也是）

用法：
    python scripts/finetune_text.py --dataset adresso --model biobert --seeds 3
    python scripts/finetune_text.py --dataset adresso --aug outputs/exp1/generated_*_lslp.jsonl
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.io import read_jsonl
from src.common.metrics import bin_metrics
from src.common.splits import apply_official_split, load_official_split
from src.data.dataset import load_records

MODELS = {
    "biobert": "/work/shared/plms/models/biobert-base-cased-v1.1",
    "bert": "bert-base-cased",
}


def load_tokenizer(model_dir):
    """兼容只有 vocab.txt 的 checkpoint（BioBERT 官方仓库就是这种）。

    transformers 5.x 移除了慢速 tokenizer，AutoTokenizer 在缺 tokenizer_config.json
    时会尝试"转换"，进而索要 sentencepiece/protobuf。直接从 vocab 造 BertTokenizerFast
    最稳（BioBERT 是 cased，do_lower_case=False）。
    """
    import os

    from transformers import AutoTokenizer

    if os.path.exists(os.path.join(model_dir, "tokenizer_config.json")):
        return AutoTokenizer.from_pretrained(model_dir)
    vocab = os.path.join(model_dir, "vocab.txt")
    if not os.path.exists(vocab):
        raise FileNotFoundError(f"{model_dir} 既无 tokenizer_config.json 也无 vocab.txt")
    from transformers import BertTokenizerFast
    # 注意：transformers 5.x 里 BertTokenizerFast(vocab_file=...) 会被忽略，
    # 得到只有 5 个特殊 token 的空词表（所有词都变 [UNK]，实测准确率 0.465）。
    # 正确参数名是 vocab=。
    return BertTokenizerFast(vocab=vocab, do_lower_case=False)


def make_xy(recs):
    return [r["transcript"] for r in recs], np.array([int(r["label"]) for r in recs])


def train_once(model_dir, tr_texts, tr_y, ev_texts, ev_y, seed, epochs, lr, bs, device):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    tok = load_tokenizer(model_dir)

    class DS(Dataset):
        def __init__(self, texts, ys):
            self.enc = tok(list(texts), truncation=True, max_length=256,
                           padding=True)
            self.ys = list(ys)

        def __len__(self):
            return len(self.ys)

        def __getitem__(self, i):
            item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(int(self.ys[i]))
            return item

    torch.manual_seed(seed)
    np.random.seed(seed)
    # BioBERT 官方 config.json 没有 model_type 字段，AutoConfig 会直接报
    # "Unrecognized model"。用 BertConfig 显式接管即可。
    import json as _json
    import os as _os
    from transformers import BertConfig, BertForSequenceClassification
    cfg_path = _os.path.join(model_dir, "config.json")
    cfg_raw = _json.load(open(cfg_path, encoding="utf-8"))
    cfg_raw.setdefault("model_type", "bert")
    cfg = BertConfig(**{k: v for k, v in cfg_raw.items()
                        if k in BertConfig().to_dict()})
    cfg.num_labels = 2
    model = BertForSequenceClassification.from_pretrained(
        model_dir, config=cfg).to(device)
    ds = DS(tr_texts, tr_y)
    dl = DataLoader(ds, batch_size=bs, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = max(1, len(dl) * epochs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    # 类别权重（小样本下比重采样稳）
    cnt = np.bincount(tr_y, minlength=2).astype(float)
    w = torch.tensor((cnt.sum() / (2 * np.maximum(cnt, 1))), dtype=torch.float).to(device)

    model.train()
    for _ in range(epochs):
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = torch.nn.functional.cross_entropy(out.logits, batch["labels"],
                                                     weight=w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()

    model.eval()
    ds_eval = DS(ev_texts, ev_y)
    dl_eval = DataLoader(ds_eval, batch_size=16)
    probs, preds = [], []
    with torch.no_grad():
        for batch in dl_eval:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            p = torch.softmax(logits, dim=-1)[:, 1]
            probs.extend(p.cpu().numpy().tolist())
            preds.extend(logits.argmax(-1).cpu().numpy().tolist())
    return np.array(preds), np.array(probs)


def main(args):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    recs = load_records(args.dataset)
    from src.common.config import load_paths
    off_path = Path(load_paths()["data_root"]) / "processed" / args.dataset / "official_split.jsonl"
    off = load_official_split(off_path)
    parts = apply_official_split(recs, off)
    train, test = parts["train"], parts["test"] or parts["val"]
    print(f"[data] {args.dataset}: train={len(train)} test={len(test)}")

    tr_t, tr_y = make_xy(train)
    ev_t, ev_y = make_xy(test)
    arms = [("none", tr_t, tr_y)]
    if args.aug:
        aug = [r for r in read_jsonl(args.aug) if (r.get("transcript") or "").strip()]
        print(f"[aug] {len(aug)} 条 <- {args.aug}")
        a_t, a_y = make_xy(aug)
        arms.append((f"aug{len(aug)}", tr_t + a_t, np.concatenate([tr_y, a_y])))

    model_dir = MODELS.get(args.model, args.model)
    print(f"[model] {model_dir}  device={device}")

    for name, tt, ty in arms:
        ms = []
        for s in range(args.seeds):
            pred, prob = train_once(model_dir, tt, ty, ev_t, ev_y, seed=args.seed + s,
                                    epochs=args.epochs, lr=args.lr, bs=args.batch_size,
                                    device=device)
            m = bin_metrics(ev_y, pred, prob)
            ms.append(m)
            print(f"  [{name}] seed={args.seed + s} " +
                  "  ".join(f"{k}={m[k]:.3f}" for k in ("accuracy", "f1", "mcc", "auc")))
        print(f"[{name}] " + "  ".join(
            f"{k}={np.mean([m[k] for m in ms]):.3f}±{np.std([m[k] for m in ms]):.3f}"
            for k in ("accuracy", "f1", "mcc", "auc")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adresso")
    ap.add_argument("--model", default="biobert", help="biobert / bert / 或本地路径")
    ap.add_argument("--aug", default=None)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    main(ap.parse_args())
