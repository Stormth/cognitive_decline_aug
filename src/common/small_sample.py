"""小样本下的线性模型协议：训练集内部选参，测试集只看一次。

为什么需要这一层
----------------
TJU-AD task_2_1 只有 238 条训练 / 71 条测试。在这个规模上：

    - 61 维手工特征 + C=1 的 LinearSVC：AUC 0.48（比单特征 0.64 还差）
    - 1536 维 wav2vec2(mean+std) + 标准化：AUC 0.48
    - 但单特征 pause_ratio 单独就有 AUC 0.64

也就是说**信号在，模型把它淹了**。原因有三个，都必须按训练集内部协议解决：

    1. 维度太高、样本太少 -> 需要单变量筛选（只在前一折的训练部分做）
    2. C 固定为 1 在标准化后的高维空间等于几乎不正则 -> 需要内层 CV 选 C
    3. 标准化会放大低方差方向（除以很小的 std）-> 缩放与否也应作为超参

协议（全程不碰测试集）
----------------------
    GroupKFold（按 speaker 分组）在训练集上做内层 CV
    超参三元组：(是否标准化, 保留特征数 k, 正则强度 C)
    选择准则：平衡准确率（分类）/ 负 MAE（回归）
    选定后用全部训练集重训，对测试集只预测一次

这个模块同时服务文本与音频，保证两种模态用**同一套选择协议**，否则
"音频比文本好"可能只是调参力度不同造成的假象。
"""
import numpy as np

K_GRID_SMALL = [4, 8, 16, 32, None]      # 低维手工特征
K_GRID_BIG = [16, 32, 64, 128]  # 高维神经特征（不试 None：1536 维必过拟合）
C_GRID = [0.001, 0.01, 0.1, 1.0]


def _select_k(X, y, k, task):
    """单变量筛选：f_classif / f_regression 取前 k 维。只在训练折内调用。"""
    if k is None or k >= X.shape[1]:
        return np.arange(X.shape[1])
    if task == "reg":
        from sklearn.feature_selection import f_regression
        score, _ = f_regression(X, y)
    else:
        from sklearn.feature_selection import f_classif
        score, _ = f_classif(X, y)
    score = np.nan_to_num(np.asarray(score, dtype=float))
    return np.argsort(-score)[:k]


def _fit_one(Xtr, ytr, Xev, task, scale, C):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if task == "reg":
        est = Ridge(alpha=1.0 / max(C, 1e-6))
    else:
        est = LogisticRegression(C=C, max_iter=3000, solver="liblinear",
                                 class_weight="balanced")
    steps = ([("sc", StandardScaler())] if scale else []) + [("m", est)]
    pipe = Pipeline(steps).fit(Xtr, ytr)
    if task == "reg":
        return None, pipe.predict(Xev)
    prob = pipe.predict_proba(Xev)
    return prob, pipe.predict(Xev)


def _score(y, pred, task=None):
    if task == "reg":
        return -float(np.mean(np.abs(np.asarray(y) - np.asarray(pred))))
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(y, pred))


def tuned_fit_predict(Xtr, ytr, Xev, groups, task="clf", k_grid=None,
                      c_grid=None, n_splits=5, seed=0, verbose=True):
    """返回 (pred, prob, info)。info 含选中的超参和内层 CV 分数。"""
    from sklearn.model_selection import GroupKFold

    Xtr = np.nan_to_num(np.asarray(Xtr, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    Xev = np.nan_to_num(np.asarray(Xev, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    ytr = np.asarray(ytr)

    if k_grid is None:
        k_grid = K_GRID_BIG if Xtr.shape[1] > 200 else K_GRID_SMALL
    c_grid = c_grid or C_GRID

    groups = np.asarray(groups)
    n_splits = min(n_splits, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)
    folds = list(gkf.split(Xtr, ytr, groups))

    best = None
    for scale in (True, False):
        for k in k_grid:
            # 列选择只依赖 (折, k)，与 C 无关 -> 每折算一次，所有 C 复用
            cols_per_fold = [_select_k(Xtr[tr], ytr[tr], k, task) for tr, _ in folds]
            sub = [(Xtr[tr][:, c], ytr[tr], Xtr[va][:, c], va)
                   for (tr, va), c in zip(folds, cols_per_fold)]
            for C in c_grid:
                scores = []
                for Xa, ya, Xb, va in sub:
                    _, pred = _fit_one(Xa, ya, Xb, task, scale, C)
                    scores.append(_score(ytr[va], pred, task))
                sc = float(np.mean(scores))
                if best is None or sc > best[0]:
                    best = (sc, scale, k, C)

    cv_score, scale, k, C = best
    cols = _select_k(Xtr, ytr, k, task)
    prob, pred = _fit_one(Xtr[:, cols], ytr, Xev[:, cols], task, scale, C)
    info = {"cv_score": cv_score, "scale": bool(scale),
            "k": (int(k) if k else int(Xtr.shape[1])), "C": float(C),
            "n_features": int(Xtr.shape[1]), "n_train": int(len(ytr)),
            "task": task, "folds": n_splits}
    if verbose:
        print(f"  [tune] 内层CV {cv_score:.4f} | scale={scale} k={info['k']} C={C}"
              f" （原 {Xtr.shape[1]} 维）")
    return pred, prob, info
