"""Calibrated text-only late fusion and three-way review assessment."""
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.evaluation import metrics
from src.models import Benchmark
from src.original import WORD_RE

MIN_WORDS = 5


def fit_sigmoid(raw, y):
    return LogisticRegression(C=1e4).fit(logit(np.clip(raw, 1e-6, 1-1e-6)).reshape(-1, 1), y)


def calibrated(model, raw):
    return model.predict_proba(logit(np.clip(raw, 1e-6, 1-1e-6)).reshape(-1, 1))[:, 1]


def select_policy(style, lexical, y):
    weights = np.linspace(0, 1, 21)
    alpha = float(min(weights, key=lambda a: log_loss(y, a*style + (1-a)*lexical)))
    p = alpha*style + (1-alpha)*lexical
    d = abs(style - lexical)
    candidates = []
    for low in (.25, .35, .4, .45, .5):
        for max_d in (.25, .4, .6, 1.):
            keep = ((p <= low) | (p >= 1-low)) & (d <= max_d)
            if keep.mean() >= .75:
                candidates.append(((y[keep] == (p[keep] >= .5)).mean(), keep.mean(), low, max_d))
    _, _, low, max_d = max(candidates)
    return alpha, low, max_d


def fit_policy(data, style, train, cal, policy, seed, fast):
    branches = {name: Benchmark(name, seed, include_metadata=False).fit(
        data.iloc[train], style.iloc[train], fast=fast) for name in ("M1", "M0")}
    calibrators = {name: fit_sigmoid(model.predict(data.iloc[cal], style.iloc[cal]), data.y.iloc[cal])
                   for name, model in branches.items()}
    p = [calibrated(calibrators[name], model.predict(data.iloc[policy], style.iloc[policy]))
         for name, model in branches.items()]
    alpha, low, max_d = select_policy(*p, data.y.iloc[policy].to_numpy())
    return dict(branches=branches, calibrators=calibrators, alpha=alpha, low=low, max_d=max_d)


def score_reviews(bundle, frame):
    raw = {n: m.predict(frame) for n, m in bundle["branches"].items()}
    style, lexical = [calibrated(bundle["calibrators"][n], raw[n]) for n in ("M1", "M0")]
    score = bundle["alpha"] * style + (1 - bundle["alpha"]) * lexical
    disagreement = abs(style - lexical)
    short = frame.text_.map(lambda t: len(WORD_RE.findall(t)) < MIN_WORDS).to_numpy()
    middle = (score > bundle["low"]) & (score < 1-bundle["low"])
    conflict = disagreement > bundle["max_d"]
    reasons = ["; ".join(reason for active, reason in zip(flags, (
        "Fewer than five word tokens", "Score within abstention band", "High branch disagreement"
    )) if active) for flags in zip(short, middle, conflict)]
    classification = np.where(short | middle | conflict, "Inconclusive",
                              np.where(score >= .5, "Likely generated", "Likely original"))
    return pd.DataFrame(dict(style_raw=raw["M1"], lexical_raw=raw["M0"], style=style,
                             lexical=lexical, score=score, disagreement=disagreement,
                             assessment=classification, reason=reasons), index=frame.index)


def contributions(bundle, frame):
    values = []
    for name, model in bundle["branches"].items():
        x = model.matrix(frame)
        features = model.style_names if name == "M1" else model.vectorizer.get_feature_names_out()
        if name == "M0":
            row = x.getrow(0)
            indices, value = row.indices, row.data
        else:
            indices, value = np.arange(x.shape[1]), x[0]
        weight = model.estimator.coef_[0][indices] * value
        for positions in (np.argsort(weight)[:5], np.argsort(-weight)[:5]):
            values.extend({"branch": name, "feature": features[indices[i]], "log_odds": weight[i]}
                          for i in positions if weight[i] != 0)
    return pd.DataFrame(values).drop_duplicates()


def evaluate_policy(bundle, test, out):
    p = score_reviews(bundle, test)
    y = test.y.to_numpy()
    test[["row_id", "y"]].join(p).to_csv(out / "policy_predictions.csv", index=False)
    pd.DataFrame([{"score": c, **metrics(y, p[c])}
                  for c in ("style_raw", "lexical_raw", "style", "lexical", "score")]
                 ).to_csv(out / "calibration_results.csv", index=False)
    rows = []
    for method, risk in {"score confidence": 1-2*abs(p.score-.5),
                         "score + disagreement": 1-2*abs(p.score-.5)+p.disagreement}.items():
        order = np.argsort(risk.to_numpy(), kind="stable")
        for target in np.linspace(.1, 1., 19):
            ids = order[:max(1, round(len(y)*target))]
            error = (y[ids] != (p.score.to_numpy()[ids] >= .5)).mean()
            rows.append({"method": method, "coverage": len(ids)/len(y), "risk": error})
    keep = p.assessment.ne("Inconclusive").to_numpy()
    rows.append({"method": "frozen validation policy", "coverage": keep.mean(),
                 "risk": (y[keep] != (p.score.to_numpy()[keep] >= .5)).mean() if keep.any() else np.nan})
    pd.DataFrame(rows).to_csv(out / "uncertainty_results.csv", index=False)
    p.assign(error=y != (p.score >= .5), bin=pd.cut(p.disagreement, np.linspace(0, 1, 6),
             include_lowest=True)).groupby("bin", observed=True).error.agg(["size","mean"]).to_csv(
                 out / "disagreement_results.csv")

