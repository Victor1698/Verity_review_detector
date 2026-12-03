"""Enhanced Unicode stylometry and original-review reference profiles."""
from collections import Counter
from itertools import groupby, combinations
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.original import syllables

WORDS = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
SENTENCES = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
EMOJI = re.compile(r"[\U0001f300-\U0001faff\u2600-\u27bf]")
NUMERIC = re.compile(r"\b\d+(?:[.,]\d+)*\b")
VADER = SentimentIntensityAnalyzer()
WORDLISTS = json.loads((Path(__file__).resolve().parents[1] / "resources" /
                        "linguistic_wordlists.json").read_text(encoding="utf-8"))
LENGTH_EDGES = [20, 50, 100, 200]
SELECTED = ["hapax_ratio", "dis_legomena_ratio", "ttr", "mattr20", "yules_k", "entropy",
            "mean_sentence_words", "std_sentence_words", "period_density", "stopword_ratio",
            "flesch", "repeated_3gram", "compound"]
COUNTS = ["characters", "words", "sentences", "longest_repeat"]


def frac(num, den):
    return num / den if den else 0.


def entropy(c):
    n = sum(c.values())
    return -sum((v/n) * math.log2(v/n) for v in c.values()) if n else 0.


def repeat_ratio(sequence):
    return frac(len(sequence) - len(set(sequence)), len(sequence))


def ratio_similarity(a, b):
    return frac(len(a & b), len(a | b))


def words(text):
    return WORDS.findall(text.casefold().replace("’", "'"))


def mean(x):
    return float(np.mean(x)) if len(x) else 0.


def std(x):
    return float(np.std(x)) if len(x) else 0.


def extract(raw):
    t = unicodedata.normalize("NFC", raw)
    w = words(t)
    n = len(w)
    size = len(t)
    sentences = [(s, words(s)) for s in SENTENCES.split(t.strip()) if s.strip()]
    sentence_lengths = [len(tokens) for _, tokens in sentences]
    ns = len(sentences)
    c = Counter(w)
    window_sizes = []
    if n < 20:
        window_sizes.append(frac(len(c), n))
    else:
        window = Counter(w[:20])
        window_sizes.append(len(window) / 20)
        for leaving, entering in zip(w, w[20:]):
            window[leaving] -= 1
            if not window[leaving]:
                del window[leaving]
            window[entering] += 1
            window_sizes.append(len(window) / 20)
    syl = [syllables(x) for x in w]
    sl, ss = mean(sentence_lengths), std(sentence_lengths)
    wl = [len(x) for x in w]
    result = dict(ttr=frac(len(c), n), hapax_ratio=frac(sum(v == 1 for v in c.values()), n),
        dis_legomena_ratio=frac(sum(v == 2 for v in c.values()), n),
        yules_k=frac(10000*(sum(v*v for v in c.values())-n), n*n), entropy=entropy(c),
        mattr20=mean(window_sizes), repeated_word_ratio=repeat_ratio(w),
        characters=size, words=n, sentences=ns, mean_word_length=mean(wl), std_word_length=std(wl),
        mean_sentence_words=sl, std_sentence_words=ss, sentence_cv=frac(ss, sl),
        short_sentence_ratio=frac(sum(x <= 5 for x in sentence_lengths), ns),
        long_sentence_ratio=frac(sum(x >= 25 for x in sentence_lengths), ns))
    for name, znak in zip(("comma", "period", "exclamation", "question", "semicolon", "colon", "apostrophe"), ",.!?;:'"):
        result[name+"_density"] = frac(t.count(znak) + (t.count("’") if znak == "'" else 0), size)
    result.update(uppercase_ratio=frac(sum(ch.isupper() for ch in t), sum(ch.isalpha() for ch in t)),
        digit_ratio=frac(sum(ch.isdigit() for ch in t), size),
        nonalnum_ratio=frac(sum(not ch.isalnum() and not ch.isspace() for ch in t), size),
        repeated_punctuation_ratio=frac(sum(len(m.group())-1 for m in re.finditer(r"([!?.,;:])\1+", t)), size),
        emoji_density=frac(len(EMOJI.findall(t)), size),
        stopword_ratio=frac(sum(c[x] for x in ENGLISH_STOP_WORDS.intersection(c)), n),
        contraction_ratio=frac(sum("'" in x for x in w), n))
    for name, values in WORDLISTS.items():
        wanted = [tuple(v.split()) for v in values]
        matches = sum(c[x[0]] if len(x) == 1 else
                      sum(tuple(w[i:i+len(x)]) == x for i in range(n-len(x)+1)) for x in wanted)
        if name == "negation":
            matches += sum(x.endswith("n't") for x in w)
        result[name+"_ratio"] = frac(matches, n)
    s = mean(syl)
    result.update(flesch=206.835-1.015*sl-84.6*s if n else 0.,
        flesch_kincaid=.39*sl+11.8*s-15.59 if n else 0.,
        ari=4.71*frac(sum(wl), n)+.5*sl-21.43 if n else 0.,
        mean_syllables=s, complex_word_ratio=frac(sum(k >= 3 for k in syl), n))
    for k in (2, 3, 4):
        result[f"repeated_{k}gram"] = repeat_ratio(list(zip(*(w[i:] for i in range(k)))))
    openings = [tokens[0] for _, tokens in sentences if tokens]
    result["opening_repeat"] = repeat_ratio(openings)
    result["longest_repeat"] = max((sum(1 for _ in seq) for _, seq in groupby(w)), default=0)
    # Bound expensive pairwise and sentiment work independently of input length.
    selected = sentences[:40]
    sets = [set(tokens) for _, tokens in selected]
    pairs = [ratio_similarity(a, b) for a, b in combinations(sets, 2)]
    result.update(pairwise_similarity=mean(pairs), less_than_two=float(ns < 2),
        sentence_regularity=1/(1+frac(ss, sl)) if ns >= 2 else 0.,
        opening_diversity=frac(len(set(openings)), len(openings)) if ns >= 2 else 0.,
        sentence_ttr_std=std([frac(len(set(x)), len(x)) for _, x in selected]),
        sentence_word_length_std=std([mean([len(word) for word in x]) for _, x in selected]),
        sentence_punctuation_std=std([frac(sum(unicodedata.category(ch).startswith("P") for ch in s), len(s))
                                      for s, _ in selected]),
        sentence_sentiment_std=std([VADER.polarity_scores(s[:1000])["compound"] for s, _ in selected]),
        adjacent_similarity=mean([ratio_similarity(a, b) for a, b in zip(sets, sets[1:])]),
        sentence_entropy_std=std([entropy(Counter(x)) for _, x in selected]))
    p = VADER.polarity_scores(t[:3000])
    result.update(compound=p["compound"], sentiment_positive=p["pos"], sentiment_negative=p["neg"],
        sentiment_neutral=p["neu"], subjectivity=TextBlob(t[:3000]).sentiment.subjectivity,
        number_ratio=frac(len(NUMERIC.findall(t)), n))
    return result


def extract_frame(frame):
    return pd.DataFrame([extract(t) for t in frame.text_], index=frame.index)


def length_bin(word_counts):
    return np.searchsorted(LENGTH_EDGES, word_counts, side="left")


def keys(frame, features):
    lengths = length_bin(features.words)
    rating = pd.to_numeric(frame.rating, errors="coerce")
    bands = np.select([rating.le(2), rating.eq(3), rating.ge(4)], ["low", "neutral", "high"], "")
    return list(zip(frame.category.fillna("").astype(str), bands, lengths))


def profile_keys(category, rating, length):
    full = [(category, rating, length)] if category and rating else []
    if category:
        full.append((category, length))
    return [*full, (length,), ()]


class Profiles:
    def fit(self, frame, features, minimum=50):
        self.profiles = {}
        assignments = {}
        for i, key in enumerate(keys(frame, features)):
            if frame.y.iloc[i] == 0:
                for k in profile_keys(*key):
                    assignments.setdefault(k, []).append(i)
        if () not in assignments:
            raise ValueError("Reference fitting requires original training reviews")
        values = features[SELECTED].to_numpy()
        for k, ids in assignments.items():
            if len(ids) >= minimum or k == ():
                v = values[ids]
                center = np.median(v, axis=0)
                mad = 1.4826 * np.median(abs(v-center), axis=0)
                iqr = (np.quantile(v, .75, axis=0)-np.quantile(v, .25, axis=0))/1.349
                self.profiles[k] = (len(v), center, np.where(mad > 1e-6, mad, iqr))
        return self

    def transform(self, frame, features):
        context, adjusted, matches = [], [], []
        for key, x in zip(keys(frame, features), features[SELECTED].to_numpy()):
            options = [k for k in profile_keys(*key) if k in self.profiles]
            best = options[0]
            n, median, scale = self.profiles[best]
            for option in options[1:]:
                scale = np.where(scale > 1e-6, scale, self.profiles[option][2])
            residual = np.divide(x-median, scale, out=np.zeros_like(x), where=scale > 1e-6)
            length_center = self.profiles.get((key[-1],), self.profiles[()])[1]
            context.append(np.clip(residual, -12, 12))
            adjusted.append(x-length_center)
            matches.append({"profile": str(best) if best else "global", "profile_size": n})
        f2 = features.drop(columns=COUNTS + SELECTED).join(pd.DataFrame(adjusted,
            columns=["length_residual_"+c for c in SELECTED], index=features.index))
        f3 = f2.join(pd.DataFrame(context, columns=["reference_z_"+c for c in SELECTED],
                                  index=features.index))
        return f2, f3, pd.DataFrame(matches, index=features.index)

