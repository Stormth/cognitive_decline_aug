"""Exp0 音频基线：wav -> wav2vec2/WavLM 特征 -> 线性分类器。

复现协议（备忘 8.3）：特征提一次，跨多种子 subject-disjoint 划分报 mean±std，
结果写 outputs/exp0/。真实音频从集群 data_root 读取。

运行：
    python -m src.exp0_baseline.train_audio --dry-run
    python -m src.exp0_baseline.train_audio --config configs/exp0_baseline.yaml
"""
import argparse
import json
import numpy as np

from ..common.config import load_exp, load_paths
from ..common.splits import assert_no_speaker_leak, subject_disjoint_indices
from ..common.metrics import bin_metrics, bootstrap_ci
from ..data.dataset import load_records


def extract_audio_features(audio_paths, model_name, device):
    import torch
    import torchaudio
    from transformers import Wav2Vec2Processor, Wav2Vec2Model
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2Model.from_pretrained(model_name).to(device).eval()
    feats = []
    for p in audio_paths:
        speech, sr = torchaudio.load(p)
        if speech.shape[0] > 1:
            speech = speech.mean(dim=0, keepdim=True)
        if sr != 16000:
            speech = torchaudio.functional.resample(speech, sr, 16000)
        inputs = processor(speech.squeeze(0), sampling_rate=16000,
                           return_tensors="pt", padding=True).input_values.to(device)
        with torch.no_grad():
            out = model(inputs)
        feats.append(out.last_hidden_state.mean(dim=1).cpu().numpy().squeeze(0))
    return np.vstack(feats)


def main(args):
    cfg = load_exp("exp0_baseline")
    feat_cfg = cfg["feature"]
    dry = args.dry_run
    device = "cpu" if dry else feat_cfg["device"]
    if not dry:
        import torch
        device = "cuda" if torch.cuda.is_available() and device == "cuda" else "cpu"

    recs = load_records(cfg["dataset"], dry_run=dry)
    y = np.array([r["label"] for r in recs])
    speakers = [r[cfg.get("speaker_col", "speaker")] for r in recs]
    print(f"全量样本={len(recs)}  device={device}")

    if dry:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(len(recs), 64))
        X[:, 0] += y * 0.8  # 注入微弱标签信号
    else:
        X = extract_audio_features([r["audio_path"] for r in recs],
                                   feat_cfg["audio_model"], device)

    from sklearn.svm import LinearSVC
    seeds = cfg["eval"]["seeds"]
    val_frac = cfg["split"].get("val_frac", 0.2)
    all_metrics = {k: [] for k in ("accuracy", "f1", "mcc")}
    first_pred = first_yval = None
    for seed in seeds:
        tr_idx, va_idx = subject_disjoint_indices(speakers, val_frac, seed)
        tr_sp = {speakers[i] for i in tr_idx}
        va_sp = {speakers[i] for i in va_idx}
        assert_no_speaker_leak([{"speaker": s} for s in tr_sp],
                               [{"speaker": s} for s in va_sp], "speaker")
        clf = LinearSVC(C=cfg["classifier"]["C"], dual=True, max_iter=5000).fit(X[tr_idx], y[tr_idx])
        pred = clf.predict(X[va_idx])
        m = bin_metrics(y[va_idx], pred)
        for k in all_metrics:
            if k in m:
                all_metrics[k].append(m[k])
        if seed == seeds[0]:
            first_pred, first_yval = pred, y[va_idx]

    print("[Exp0 audio baseline] mean±std over seeds", seeds)
    summary = {}
    for k, vals in all_metrics.items():
        arr = np.array(vals)
        summary[k] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}
        print(f"  {k:9s}: {arr.mean():.4f} ± {arr.std(ddof=0):.4f}")
    if first_pred is not None:
        _, lo, hi = bootstrap_ci(first_yval, first_pred, "accuracy",
                                 cfg["eval"]["bootstrap"], cfg["eval"]["ci"], seed=seeds[0])
        summary["accuracy_ci_seed0"] = [lo, hi]
        print(f"  accuracy 95%CI (seed={seeds[0]}): [{lo:.3f}, {hi:.3f}]")

    if not dry:
        paths = load_paths()
        out = paths["out_root"] / "exp0" / "audio_baseline.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"config": cfg["feature"], "dataset": cfg["dataset"],
                                   "seeds": seeds, "n_samples": len(recs),
                                   "metrics": summary}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"结果已写入 {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp0_baseline.yaml")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
