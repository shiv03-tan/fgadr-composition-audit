"""Grading, segmentation, calibration and selective-prediction metrics."""
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score, roc_curve


def grading_metrics(y, pred, cls_prob, cum_prob, referable_from=2):
    y, pred = np.asarray(y), np.asarray(pred)
    ref_true = (y >= referable_from).astype(int)
    ref_score = cum_prob[:, referable_from - 1]
    out = {
        "acc": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=list(range(cls_prob.shape[1])), zero_division=0),
        "qwk": cohen_kappa_score(y, pred, weights="quadratic", labels=list(range(cls_prob.shape[1]))),
        "ece": ece(cls_prob, y),
        "brier": brier(cls_prob, y),
    }
    if 0 < ref_true.sum() < len(ref_true):
        out["ref_auc"] = roc_auc_score(ref_true, ref_score)
        fpr, tpr, _ = roc_curve(ref_true, ref_score)
        for spec in (0.80, 0.90):
            ok = (1 - fpr) >= spec
            out[f"ref_sens@spec{int(spec*100)}"] = float(tpr[ok].max()) if ok.any() else 0.0
    return out


def ece(prob, y, n_bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    acc = (pred == np.asarray(y)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def reliability(prob, y, n_bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    acc = (pred == np.asarray(y)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append(((lo + hi) / 2, acc[m].mean(), conf[m].mean(), int(m.sum())))
    return np.array(rows)


def brier(prob, y):
    onehot = np.eye(prob.shape[1])[np.asarray(y)]
    return float(((prob - onehot) ** 2).sum(1).mean())


# ----------------------------------------------------------------------------- segmentation
def dice_iou_from_stats(inter, psum, tsum, eps=1e-8):
    """Dataset-level Dice/IoU from per-image sums (arrays N,L). NaN where lesion never annotated."""
    I, P, Tt = inter.sum(0), psum.sum(0), tsum.sum(0)
    dice = 2 * I / (P + Tt + eps)
    iou = I / (P + Tt - I + eps)
    dice[Tt == 0] = np.nan
    iou[Tt == 0] = np.nan
    return dice, iou


# ----------------------------------------------------------------------------- selective prediction
def risk_coverage(score, error):
    """score: higher = more uncertain (deferred first). Returns coverage, risk arrays and AURC."""
    order = np.argsort(score)                     # most confident first
    err = np.asarray(error, float)[order]
    n = len(err)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    return cov, risk, float(risk.mean())


def risk_at_coverage(cov, risk, c):
    i = np.searchsorted(cov, c)
    return float(risk[min(i, len(risk) - 1)])


# ----------------------------------------------------------------------------- bootstrap
def bootstrap_ci(fn, n, B=1000, seed=0, alpha=0.05):
    """fn(idx) -> dict of metrics. Returns {metric: (lo, hi)}."""
    rng = np.random.default_rng(seed)
    vals = {}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        try:
            m = fn(idx)
        except ValueError:
            continue
        for k, v in m.items():
            if v is not None and np.isfinite(v):
                vals.setdefault(k, []).append(v)
    return {k: (float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2))))
            for k, v in vals.items()}
