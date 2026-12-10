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
from ..common.splits import assert_no_speaker_leak, resolve_official, subject_disjoint_indices
from ..common.metrics import bin_metrics, bootstrap_ci, reg_metrics
from ..common.feature_cache import audio_items, cached_matrix
from ..common.small_sample import tuned_fit_predict
from ..data.dataset import load_records


def _load_wav(path):
    """读音频，返回 (1,T) float32 tensor + sr。

    优先 soundfile：新版 torchaudio 的 load() 走 torchcodec，集群没装会直接 ImportError。
    """
    import torch
    try:
        import soundfile as sf
        w, sr = sf.read(path, dtype="float32", always_2d=False)
        if w.ndim > 1:
            w = w.mean(axis=1)
        return torch.from_numpy(w).unsqueeze(0), sr
    except Exception:
        import torchaudio
        return torchaudio.load(path)


def extract_audio_features(audio_paths, model_name, device, pool="mean_std"):
    """wav2vec2 帧级表示 -> 句级向量。

    pool="mean_std"（默认）：[时间均值 ‖ 时间标准差]，1536 维。
        标准差这一半几乎免费（同一次 forward），但它保留了"说话过程中
        表征有多不稳定"——均值池化恰好把这一维抹掉了。
    pool="mean"：只取均值，768 维（旧行为，用于与历史结果对齐）。
    """
    import torch
    from transformers import AutoConfig

    # wav2vec2 与 wavlm 的 Processor/Model 类不能混用（拿 Wav2Vec2Model 加载 WavLM 会报错）
    mt = AutoConfig.from_pretrained(model_name).model_type
    if mt == "wavlm":
        from transformers import Wav2Vec2FeatureExtractor as _Proc
        from transformers import WavLMModel as _Model
    else:
        from transformers import Wav2Vec2Model as _Model
        from transformers import Wav2Vec2Processor as _Proc
    processor = _Proc.from_pretrained(model_name)
    model = _Model.from_pretrained(model_name).to(device).eval()
    feats = []
    for i, p in enumerate(audio_paths):
        speech, sr = _load_wav(p)
        if speech.shape[0] > 1:
            speech = speech.mean(dim=0, keepdim=True)
        if sr != 16000:
            import torchaudio
            speech = torchaudio.functional.resample(speech, sr, 16000)
        # 分窗前向：WavLM 的相对位置偏置是 O(T²)，整条 40–60s 录音一次前向要吃 8GB+。
        # 按 ≤10s 切窗、各自取帧、最后统一池化，既省显存又保留"全片统计"。
        wav = speech.squeeze(0)
        win = 16000 * 10
        chunks = [wav[i:i + win] for i in range(0, len(wav), win)] or [wav]
        chunks = [c for c in chunks if len(c) >= 4000][:12]      # 丢掉 <0.25s 的尾巴
        if not chunks:
            chunks = [wav]
        hs = []
        for c in chunks:
            inputs = processor(c, sampling_rate=16000,
                               return_tensors="pt", padding=True).input_values.to(device)
            with torch.no_grad():
                out = model(inputs)
            hs.append(out.last_hidden_state)                      # (1, T_c, 768)
        h = torch.cat(hs, dim=1)                                  # 拼接所有窗的帧
        mu = h.mean(dim=1).cpu().numpy().squeeze(0)
        if pool == "mean":
            feats.append(mu)
        else:
            sd = h.std(dim=1).cpu().numpy().squeeze(0)
            feats.append(np.concatenate([mu, sd]))
        if (i + 1) % 50 == 0:
            print(f"  [feat] {i + 1}/{len(audio_paths)}")
    return np.vstack(feats)


def _make_clf(kind, C):
    """w2v 走旧路径（与历史数字严格可比）；其余加 impute+标准化。"""
    from sklearn.svm import LinearSVC
    if kind == "w2v":
        return LinearSVC(C=C, dual=True, max_iter=5000)
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),   # 短音频/无转录会产出 NaN
        ("sc", StandardScaler()),
        ("clf", LinearSVC(C=C, dual=True, max_iter=5000)),
    ])


def _make_reg(kind, alpha=1.0):
    from sklearn.linear_model import Ridge
    if kind == "w2v":
        return Ridge(alpha=alpha)
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()),
                     ("reg", Ridge(alpha=alpha))])


def main(args):
    cfg = load_exp("exp0_baseline")
    if args.dataset:
        cfg["dataset"] = args.dataset
    if getattr(args, "audio_model", None):
        cfg["feature"]["audio_model"] = args.audio_model
    feat_cfg = cfg["feature"]
    dry = args.dry_run
    device = "cpu" if dry else feat_cfg["device"]
    if not dry:
        import torch
        device = "cuda" if torch.cuda.is_available() and device == "cuda" else "cpu"

    recs_all = load_records(cfg["dataset"], dry_run=dry)
    target = getattr(args, "target", None) or cfg.get("target", "label")
    # 同上：特征在全量上算一次并缓存，三个 target 共用
    keep = [i for i, r in enumerate(recs_all)
            if target != "moca" or r.get("moca") is not None]
    recs = [recs_all[i] for i in keep]
    if target == "moca":
        y = np.array([float(r["moca"]) for r in recs])
    elif target == "binary":
        y = np.array([int(r.get("label_bin", 0 if r["label"] == 0 else 1)) for r in recs])
    else:
        y = np.array([r["label"] for r in recs])
    speakers = [r[cfg.get("speaker_col", "speaker")] for r in recs]
    print(f"全量样本={len(recs)}  device={device}")

    kind = getattr(args, "audio_feat", None) or cfg["feature"].get("audio_feat", "w2v")
    _t = getattr(args, "tune", "auto")
    tune = (kind != "w2v") if _t == "auto" else (_t == "on")
    from ..data.acoustic_features import extract_temporal_features
    if dry:
        rng = np.random.default_rng(42)
        X_all = rng.normal(size=(len(recs_all), 64))
        X_all[:, 0] += np.array([r["label"] for r in recs_all]) * 0.8  # 注入微弱标签信号
        X = X_all[keep]
    else:
        # w2v 一律按 mean+std 算并存缓存：均值那一半与原实现完全一致，
        # 这样 w2v / w2v_stat 两种口径共用一份缓存，且基线数字可复现。
        X_w2v = None
        if kind in ("w2v", "w2v_stat", "both"):
            X_w2v = cached_matrix("audio", cfg["dataset"], feat_cfg["audio_model"] + "|mean_std",
                                  audio_items(recs_all),
                                  lambda: extract_audio_features([r["audio_path"] for r in recs_all],
                                                                 feat_cfg["audio_model"], device,
                                                                 pool="mean_std"))
        X_tmp = None
        if kind in ("temporal", "both"):
            vad_mode = getattr(args, "vad_mode", "relative") or "relative"
            vad_db = getattr(args, "vad_db", None)
            if vad_db is None:
                vad_db = -35.0 if vad_mode == "absolute" else 8.0
            # 口径进缓存键：换 VAD 必须重算，不能命中旧特征
            tag = f"temporal_v1|{vad_mode}|{vad_db:g}"
            X_tmp = cached_matrix("acoustic", cfg["dataset"], tag,
                                  audio_items(recs_all),
                                  lambda: extract_temporal_features(
                                      recs_all, vad_mode=vad_mode, delta_db=vad_db))
        if kind == "w2v":
            X = X_w2v[:, :768][keep]
        elif kind == "w2v_stat":
            X = X_w2v[keep]
        elif kind == "temporal":
            X = X_tmp[keep]
        elif kind == "both":
            X = np.hstack([X_w2v, X_tmp])[keep]
        else:
            raise SystemExit(f"未知 --audio-feat {kind}（w2v/w2v_stat/temporal/both）")

    from sklearn.svm import LinearSVC

    def save(summary):
        if dry:
            return
        paths = load_paths()
        default_ds = load_exp("exp0_baseline")["dataset"]
        tag = "" if target == "label" else f"_{target}"
        if kind != "w2v":
            tag += f"_{kind}"
        if kind in ("temporal", "both"):
            _vm = getattr(args, "vad_mode", "relative") or "relative"
            if _vm != "relative":
                tag += f"_{_vm}"
        if tune:
            tag += "_tuned"
        name = (f"audio_baseline{tag}.json" if cfg["dataset"] == default_ds
                else f"audio_baseline_{cfg['dataset']}{tag}.json")
        out = paths["out_root"] / "exp0" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        extra = {}
        if kind in ("temporal", "both"):
            _vm = getattr(args, "vad_mode", "relative") or "relative"
            _vd = getattr(args, "vad_db", None)
            extra = {"vad_mode": _vm,
                     "vad_db": (-35.0 if _vm == "absolute" else 8.0) if _vd is None else _vd}
        out.write_text(json.dumps({"config": cfg["feature"], "dataset": cfg["dataset"],
                                   "target": target, "audio_feat": kind,
                                   "n_samples": len(recs), **extra,
                                   "metrics": summary},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已写入 {out}")

    off = resolve_official(cfg, args.official_split, recs, dataset=cfg["dataset"])

    # ---- MoCA 连续回归（Ridge on wav2vec2 均值池化特征）----
    if target == "moca":
        from sklearn.linear_model import Ridge
        if off is not None:
            tr_idx, ev_idx, ev_name = off
        else:
            tr_idx, ev_idx = subject_disjoint_indices(speakers, cfg["split"].get("val_frac", 0.2), 42)
            ev_name = "val"
        if tune:
            pred, _, tinfo = tuned_fit_predict(
                X[tr_idx], y[tr_idx], X[ev_idx],
                [speakers[i] for i in tr_idx], task="reg")
        else:
            pred = _make_reg(kind, 1.0).fit(X[tr_idx], y[tr_idx]).predict(X[ev_idx])
            tinfo = None
        m = reg_metrics(y[ev_idx], pred)
        base_mae = float(np.mean(np.abs(y[ev_idx] - y[tr_idx].mean())))
        print(f"[Exp0 audio MoCA | {ev_name}] train={len(tr_idx)} eval={len(ev_idx)}")
        summary = {k: {"mean": float(v), "std": 0.0} for k, v in m.items()}
        for k, v in m.items():
            print(f"  {k:9s}: {v:.4f}")
        summary["mae_of_mean_baseline"] = {"mean": base_mae, "std": 0.0}
        print(f"  均值基线 MAE: {base_mae:.4f}")
        summary["_split"] = {"mode": "official" if off is not None else "seed-random",
                             "eval": ev_name, "n_train": len(tr_idx), "n_eval": len(ev_idx)}
        if tinfo:
            summary["_tune"] = tinfo
        save(summary)
        return

    if off is not None:
        tr_idx, ev_idx, ev_name = off
        if tune:
            pred, prob, tinfo = tuned_fit_predict(
                X[tr_idx], y[tr_idx], X[ev_idx],
                [speakers[i] for i in tr_idx], task="clf")
            if prob is not None and prob.shape[1] != 2:
                prob = None
            elif prob is not None:
                prob = prob[:, 1]
        else:
            clf = _make_clf(kind, cfg["classifier"]["C"]).fit(X[tr_idx], y[tr_idx])
            pred = clf.predict(X[ev_idx])
            prob = clf.decision_function(X[ev_idx]) if cfg.get("num_classes", 2) <= 2 else None
            tinfo = None
        m = bin_metrics(y[ev_idx], pred, prob)
        print(f"[Exp0 audio | 官方划分] train={len(tr_idx)} {ev_name}={len(ev_idx)}")
        summary = {k: {"mean": float(v), "std": 0.0} for k, v in m.items()}
        for k, v in m.items():
            print(f"  {k:9s}: {v:.4f}")
        _, lo, hi = bootstrap_ci(y[ev_idx], pred, "accuracy",
                                 cfg["eval"]["bootstrap"], cfg["eval"]["ci"], seed=42)
        summary["accuracy_ci"] = [lo, hi]
        summary["_split"] = {"mode": "official", "eval": ev_name,
                             "n_train": len(tr_idx), "n_eval": len(ev_idx)}
        if tinfo:
            summary["_tune"] = tinfo
        print(f"  accuracy 95%CI: [{lo:.3f}, {hi:.3f}]")
        save(summary)
        return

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
        clf = _make_clf(kind, cfg["classifier"]["C"]).fit(X[tr_idx], y[tr_idx])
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

    summary["_split"] = {"mode": "seed-random", "seeds": seeds, "val_frac": val_frac}
    save(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp0_baseline.yaml")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--official-split", default=None,
                    help="官方划分 jsonl 路径；传 auto 用 data_root/processed/<dataset>/official_split.jsonl")
    ap.add_argument("--audio-model", default=None, help="覆盖 configs 里的 audio_model")
    ap.add_argument("--target", default=None,
                    help="label(默认)/binary(正常 vs 受损)/moca(连续回归)")
    ap.add_argument("--audio-feat", default=None,
                    help="w2v(均值池化,旧行为)/w2v_stat(均值+标准差)/"
                         "temporal(停顿语速F0)/both(拼接)")
    ap.add_argument("--vad-mode", choices=["relative", "floor", "absolute"], default="relative",
                    help="停顿 VAD 口径（temporal/both 生效）：relative=旧口径，"
                         "floor=p10+delta，absolute=绝对 dBFS")
    ap.add_argument("--vad-db", type=float, default=None,
                    help="floor 的 delta_db（默认 8）或 absolute 的 dBFS（默认 -35）")
    ap.add_argument("--max-iter", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--tune", default="auto", choices=["auto", "on", "off"],
                    help="训练集内层CV选(标准化/k/C)；auto=非w2v口径默认开")
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
