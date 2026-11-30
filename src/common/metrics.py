"""量化指标：准确率/F1/MCC/AUC/RER + bootstrap CI + 配对 McNemar 检验。

设计依据见研究备忘 8.3 节：
- 单点准确率不可信 -> 多种子 mean±std + bootstrap CI
- 基线高低不可比 -> RER = 增益/(100-基线)
- 同测试集配对比较 -> McNemar 检验（而非独立比例 z 检验）
"""
import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score


def bin_metrics(y_true, y_pred, y_prob=None, average=None):
    """分类指标。二分类默认 average=binary；多分类自动切 macro，且不报 AUC。

    保持二分类行为与历史结果完全一致（average 仍为 "binary"、仍报 auc）。
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_cls = len(np.unique(y_true))
    avg = average or ("binary" if n_cls <= 2 else "macro")
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average=avg, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    if y_prob is not None and n_cls == 2:
        out["auc"] = roc_auc_score(y_true, y_prob)
    return out


def reg_metrics(y_true, y_pred):
    """回归指标：MoCA 连续严重度预测用。MAE/RMSE 是临床可解释量，Spearman 看序关系。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    out = {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "pearson": float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 0 else 0.0,
        "spearman": float(stats.spearmanr(y_true, y_pred).statistic),
    }
    return out


def rer(baseline, augmented):
    """相对错误率下降 (%)。baseline/augmented 用 0-1 或 0-100 均可，返回百分点%."""
    b, a = float(baseline), float(augmented)
    if b > 1:
        b, a = b / 100.0, a / 100.0
    err_b, err_a = 1.0 - b, 1.0 - a
    if err_b <= 0:
        return 0.0
    return (err_b - err_a) / err_b * 100.0


def bootstrap_ci(y_true, y_pred, metric="accuracy", n_boot=2000, ci=0.95, seed=42,
                 y_prob=None):
    """对测试集有放回重采样，返回 (point, lo, hi)。

    y_prob 要一起传：否则 auc 这类需要打分的指标拿不到，bootstrap 会 KeyError。
    """
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    point = bin_metrics(y_true, y_pred, y_prob)[metric]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2 and metric == "auc":
            continue
        pb = None if y_prob is None else np.asarray(y_prob)[idx]
        try:
            vals.append(bin_metrics(y_true[idx], y_pred[idx], pb)[metric])
        except (KeyError, ValueError):
            continue
    if not vals:
        return float(point), float("nan"), float("nan")
    lo, hi = np.quantile(vals, [(1 - ci) / 2, (1 + ci) / 2])
    return float(point), float(lo), float(hi)


def mcnemar(y_true, pred_a, pred_b, exact=True):
    """配对比较两模型在同一测试集上的预测差异。
    返回 (b, c, p)；b=pred_a对/pred_b错, c=pred_a错/pred_b对。
    p<0.05 表示两模型有显著差异。
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    b = int(np.sum((pred_a == y_true) & (pred_b != y_true)))
    c = int(np.sum((pred_a != y_true) & (pred_b == y_true)))
    if b + c == 0:
        return b, c, 1.0
    p = stats.binomtest(b, b + c, 0.5, alternative="two-sided").pvalue if exact \
        else stats.chisquare([b, c]).pvalue
    return b, c, float(p)


def report_table(y_true, pred_base, pred_aug, n_boot=2000, ci=0.95, seed=42,
                 prob_base=None, prob_aug=None):
    """输出基线 vs 增广的完整对比字典（含 RER 与 McNemar）。"""
    base = bin_metrics(y_true, pred_base, prob_base)
    aug = bin_metrics(y_true, pred_aug, prob_aug)
    row = {"base": base, "aug": aug}
    for m in base:
        _, lo, hi = bootstrap_ci(y_true, pred_aug, m, n_boot, ci, seed, prob_aug)
        row[f"aug_{m}_ci"] = [lo, hi]
        row[f"rer_{m}"] = rer(base[m], aug[m])
    b, c, p = mcnemar(y_true, pred_base, pred_aug)
    row["mcnemar"] = {"b": b, "c": c, "p": p, "significant": p < 0.05}
    return row


def format_report(row, name="method"):
    """把 report_table 的结果格式化成可读字符串。"""
    base, aug = row["base"], row["aug"]
    lines = [f"[{name}]"]
    for m in base:
        lo, hi = row.get(f"aug_{m}_ci", [float("nan")] * 2)
        lines.append(
            f"  {m:9s}: {base[m]:.4f} -> {aug[m]:.4f} "
            f"(RER {row.get(f'rer_{m}', float('nan')):+.1f}%, "
            f"95%CI [{lo:.3f}, {hi:.3f}])"
        )
    mc = row["mcnemar"]
    lines.append(
        f"  McNemar  : b={mc['b']}, c={mc['c']}, p={mc['p']:.4f} "
        f"({'显著' if mc['significant'] else '不显著'})"
    )
    return "\n".join(lines)
