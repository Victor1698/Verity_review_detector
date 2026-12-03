"""Metrics, paired uncertainty, and capacity simulation."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score)


def metrics(y, score, threshold=.5):
    y = np.asarray(y)
    score = np.asarray(score)
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    bins = np.minimum((score * 10).astype(int), 9)
    ece = sum(np.sum(bins == k) * abs(y[bins == k].mean() - score[bins == k].mean())
              for k in np.unique(bins)) / len(y)
    return dict(n=len(y), accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                auc=roc_auc_score(y, score) if np.unique(y).size == 2 else np.nan,
                average_precision=average_precision_score(y, score) if y.sum() else np.nan,
                brier=brier_score_loss(y, score), log_loss=log_loss(y, score, labels=[0, 1]),
                ece=ece, tn=tn, fp=fp, fn=fn, tp=tp,
                fpr=fp/(fp+tn) if fp+tn else np.nan, fnr=fn/(fn+tp) if fn+tp else np.nan)


def paired(y, baseline, hybrid, repeats=10000, groups=None, seed=42):
    y, baseline, hybrid = map(np.asarray, (y, baseline, hybrid))
    b, h = baseline >= .5, hybrid >= .5
    agree_b, agree_h = b == y, h == y
    baseline_only = int((agree_b & ~agree_h).sum())
    hybrid_only = int((agree_h & ~agree_b).sum())
    discordant = baseline_only + hybrid_only
    test = dict(both_correct=int((agree_b & agree_h).sum()), baseline_only=baseline_only,
                hybrid_only=hybrid_only, both_wrong=int((~agree_b & ~agree_h).sum()),
                method="exact two-sided McNemar (nominal)" if groups is None else "paired cluster bootstrap",
                p_value=(float(binomtest(hybrid_only, discordant, .5).pvalue)
                         if discordant else 1.) if groups is None else None)
    if groups is None:
        test["assumption"] = "Independent review pairs; detected related reviews weaken this assumption"
    ids = np.arange(len(y)) if groups is None else np.unique(groups, return_inverse=True)[1]
    k = int(ids.max()) + 1
    rng = np.random.default_rng(seed)
    orders = [np.argsort(s, kind="stable") for s in (baseline, hybrid)]
    tie_starts = [np.r_[0, np.flatnonzero(np.diff(s[o])) + 1] for s, o in zip((baseline, hybrid), orders)]

    def auc(weights, order, starts, pos, neg):
        if not pos or not neg:
            return np.nan
        w = weights[order]
        t = y[order]
        positive = np.add.reduceat(w * t, starts)
        negative = np.add.reduceat(w * (1 - t), starts)
        return (positive @ (np.cumsum(negative) - .5 * negative)) / (pos * neg)

    def delta(weights):
        pos = weights @ y
        neg = weights.sum() - pos
        f1 = [2 * (weights @ (p & (y == 1))) / max(pos + weights @ p, 1) for p in (b, h)]
        a0, a1 = [auc(weights, o, t, pos, neg) for o, t in zip(orders, tie_starts)]
        return ((weights @ agree_h - weights @ agree_b) / (pos + neg), f1[1]-f1[0], a1-a0)

    samples = np.array([delta(np.bincount(rng.integers(k, size=k), minlength=k)[ids])
                        for _ in range(repeats)])
    point = delta(np.ones(len(y), dtype=int))
    rows = []
    for i, metric in enumerate(("accuracy", "f1", "auc")):
        valid = samples[np.isfinite(samples[:, i]), i]
        low, high = np.quantile(valid, [.025, .975]) if valid.size else (np.nan, np.nan)
        rows.append(dict(metric=metric, difference=point[i], lower=low, upper=high,
                         valid_resamples=len(valid), unit="cluster" if groups is not None else "review"))
    return rows, test


def moderation(y, score, volume, prevalence, capacity, minutes=2, inspection_cost=0,
               alert_cost=0, missed_cost=0, threshold=None, random=False):
    """Reweight empirical class-conditional score distributions to a scenario prior."""
    y, score = np.asarray(y), np.asarray(score)
    if not ((y == 0).any() and (y == 1).any()):
        raise ValueError("Moderation simulation requires both benchmark labels")
    if not (0 <= prevalence <= 1 and min(volume, capacity, minutes,
                                          inspection_cost, alert_cost, missed_cost) >= 0):
        raise ValueError("Use a valid prevalence and non-negative scenario inputs")
    pos = volume * prevalence
    neg = volume - pos
    positive = np.where(y == 1, pos / (y == 1).sum(), 0.)
    negative = np.where(y == 0, neg / (y == 0).sum(), 0.)
    if random:
        fraction = min(capacity / volume, 1.) if volume else 0.
        tp, fp = pos * fraction, neg * fraction
    elif threshold is not None:
        tp, fp = positive[score >= threshold].sum(), negative[score >= threshold].sum()
    else:
        # Pool score ties so queue estimates do not depend on row order.
        bins = pd.DataFrame({"score": score, "p": positive, "n": negative}).groupby("score").sum()
        bins = bins.sort_index(ascending=False)
        mass = bins.p + bins.n
        take = np.minimum(mass, np.maximum(0, capacity - (mass.cumsum() - mass)))
        fraction = take.divide(mass.where(mass.gt(0))).fillna(0)
        tp, fp = (fraction * bins.p).sum(), (fraction * bins.n).sum()
    tp, fp = float(np.clip(tp, 0, pos)), float(np.clip(fp, 0, neg))
    queue, missed = tp + fp, pos - tp
    precision = tp / queue if queue else 0.
    return dict(inspected=queue, detected=tp, false_alerts=fp, missed=missed,
                precision=precision, coverage=tp/pos if pos else 0.,
                lift=precision/prevalence if prevalence else 0., hours=queue*minutes/60,
                workload_reduction=1-queue/volume if volume else 0.,
                cost=queue*inspection_cost + fp*alert_cost + missed*missed_cost)

