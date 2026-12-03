from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse
from sklearn.metrics import roc_auc_score

from src.evaluation import metrics, moderation, paired
from src.models import Benchmark, original_style
from src.policy import fit_policy, score_reviews


@pytest.fixture
def fiction():
    # Synthetic test fixture for execution and isolation checks only.
    return pd.DataFrame({"text_": [("The concrete strap broke near the hinge" if i%2==0 else
                                   "I highly recommend this spectacular and useful product") + f" {i}"
                                  for i in range(50)],
                         "y":np.arange(50)%2, "category":"Fitted", "rating":5.})


@pytest.mark.parametrize("name", ["M0","M1","M2","M3","M4"])
def test_probabilities_after_roundtrip(fiction, name):
    model = Benchmark(name).fit(fiction, fast=True)
    holdout = pd.DataFrame({"text_":["This is a quetzal test review."],
                            "category":["Unseen"], "rating":[None]})
    p = model.predict(holdout)
    assert p.shape == (1,)
    assert 0 <= p[0] <= 1
    f = BytesIO()
    joblib.dump(model, f)
    f.seek(0)
    assert joblib.load(f).predict(holdout) == pytest.approx(p)
    if name in ("M0","M4"):
        assert "quetzal" not in model.vectorizer.vocabulary_
        assert issparse(model.matrix(holdout))
    if name in ("M1","M4"):
        assert model.scaler.mean_[model.style_names.index("rating")] == 5


def test_policy_uses_text_only_and_short_abstention(fiction):
    model = fit_policy(fiction, original_style(fiction), np.arange(30), np.arange(30,40),
                       np.arange(40,50), 42, True)
    assert "rating" not in model["branches"]["M1"].style_names
    p = score_reviews(model, pd.DataFrame({"text_":["okay", fiction.text_.iloc[0]]}))
    assert p.assessment.iloc[0] == "Inconclusive"
    assert p.score.between(0,1).all()


def test_paired_weighted_auc_and_exact_counts():
    y = [0,1,1,0,1,0]
    p = [.2,.3,.7,.45,.3,.2]
    q = [.15,.8,.7,.7,.35,.1]
    rows, test = paired(y, p, q, repeats=40)
    assert rows[2]["difference"] == pytest.approx(roc_auc_score(y,q)-roc_auc_score(y,p))
    assert test["hybrid_only"] == 1
    assert test["baseline_only"] == 1
    _, clustered = paired(y, p, q, repeats=40, groups=[0,0,1,2,3,3])
    assert clustered["p_value"] is None


@pytest.mark.parametrize("p,k", [(0,0),(1,1000),(.05,0),(.05,500),(.05,10000)])
def test_business_feasibility(p, k):
    out = moderation([0,0,1,1], [.2,.8,.9,.6], 10000, p, k,
                     inspection_cost=2, alert_cost=3, missed_cost=5)
    assert out["detected"] <= 10000*p
    assert out["false_alerts"] <= 10000*(1-p)
    assert out["inspected"] <= k + 1e-8
    assert 0 <= out["coverage"] <= 1
    assert out["cost"] == pytest.approx(out["inspected"]*2 + out["false_alerts"]*3 + out["missed"]*5)


def test_single_class_auc_is_unavailable():
    assert np.isnan(metrics([1,1], [.2,.8])["auc"])

