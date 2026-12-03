"""Train-only feature transformations shared by evaluation and inference."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.original import text_features

BASE_MODELS = ("M0", "M1", "M2", "M3", "M4")


def original_style(frame):
    return pd.DataFrame([text_features(text) for text in frame.text_], index=frame.index)


def word_vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def metadata(frame):
    rating = pd.to_numeric(frame.rating, errors="coerce").astype(float)
    return pd.DataFrame({
        "rating": rating, "extreme_rating": rating.isin([1., 5.]).astype(float),
    }, index=frame.index)


class Benchmark:
    def __init__(self, model, seed=42, include_metadata=True, include_category=True, excluded=()):
        self.model = model
        self.seed = seed
        self.include_metadata = include_metadata
        self.include_category = include_category
        self.excluded = excluded

    def style(self, frame, original, fit=False):
        style = original.copy()
        if self.include_metadata:
            columns = metadata(frame)
            if fit:
                self.rating_median = float(columns.rating.median()) if columns.rating.notna().any() else 3.
            columns["rating"] = columns.rating.fillna(self.rating_median)
            style = pd.concat([style, columns], axis=1)
            if self.include_category:
                categories = frame[["category"]].fillna("").astype(str)
                if fit:
                    self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(categories)
                encoded = self.encoder.transform(categories)
                style = pd.concat([style, pd.DataFrame(
                    encoded, index=style.index,
                    columns=["cat_" + c for c in self.encoder.categories_[0]],
                )], axis=1)
        return style.drop(columns=self.excluded, errors="ignore")

    def matrix(self, frame, original=None, fit=False, lexical=None):
        if self.model in ("M0", "M4"):
            if lexical is None:
                lexical = self.vectorizer.transform(frame.text_)
            if self.model == "M0":
                return lexical
        style = self.style(frame, original if original is not None else original_style(frame), fit)
        if fit:
            self.style_names = list(style)
        if self.model in ("M1", "M4"):
            if fit:
                self.scaler = StandardScaler().fit(style)
            style = self.scaler.transform(style)
        if self.model == "M4":
            return sparse.hstack([lexical, sparse.csr_matrix(style)], format="csr")
        return style

    def fit(self, frame, original=None, lexical_cache=None, fast=False):
        if self.model in ("M0", "M4"):
            if lexical_cache is None:
                self.vectorizer = word_vectorizer()
                lexical = self.vectorizer.fit_transform(frame.text_)
            else:
                self.vectorizer, lexical = lexical_cache
        else:
            lexical = None
        x = self.matrix(frame, original, fit=True, lexical=lexical)
        if self.model == "M2":
            self.estimator = RandomForestClassifier(
                n_estimators=30 if fast else 300, n_jobs=4, random_state=self.seed)
        elif self.model == "M3":
            self.estimator = HistGradientBoostingClassifier(
                max_iter=40 if fast else 300, learning_rate=.08, random_state=self.seed)
        else:
            self.estimator = LogisticRegression(
                C=1. if self.model == "M1" else 2.,
                max_iter=3000 if self.model == "M4" else 2000,
                random_state=self.seed)
        self.estimator.fit(x, frame.y)
        return self

    def predict(self, frame, original=None, lexical=None):
        return self.estimator.predict_proba(self.matrix(frame, original, lexical=lexical))[:, 1]

