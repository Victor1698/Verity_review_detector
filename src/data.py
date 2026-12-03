"""Benchmark-compatible cleaning and candidate-verified related text groups."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re
import unicodedata

from datasketch import MinHash, MinHashLSH
import numpy as np
import pandas as pd

SEED = 42
SOURCE = "https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset"
TRANSLATION = str.maketrans("‘’“”–—", "''\"\"--")


def digest(path):
    with Path(path).open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).translate(TRANSLATION).casefold().split())


def read_data(path):
    data = pd.read_csv(path)
    required = {"text_", "label", "rating", "category"}
    if missing := required.difference(data):
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    return data


def clean(raw, strict=True):
    data = raw.copy().assign(row_id=np.arange(len(raw)))
    reason = pd.Series("", index=data.index)
    reason.loc[data.text_.isna()] = "missing_text"
    reason.loc[reason.eq("") & data.label.isna()] = "missing_label"
    if strict:
        reason.loc[reason.eq("") & ~data.label.isin(["OR", "CG"])] = "invalid_label"
        reason.loc[reason.eq("") & data.text_.fillna("").str.strip().eq("")] = "empty_text"
    valid = data.loc[reason.eq("")]
    counts = valid.groupby("text_").label.nunique()
    conflicts = counts[counts.gt(1)].index
    reason.loc[valid.index[valid.text_.isin(conflicts)]] = "conflicting_labels"
    valid = data.loc[reason.eq("")]
    reason.loc[valid.index[valid.text_.duplicated()]] = "exact_duplicate"
    data = data.loc[reason.eq("")].reset_index(drop=True)
    data["y"] = data.label.eq("CG").astype(int)
    data["analysis"] = data.text_.map(lambda t: unicodedata.normalize("NFC", t))
    removals = pd.DataFrame({"row_id": np.arange(len(raw)), "reason": reason})
    return data, removals.loc[reason.ne("")]


def prepare(path, out):
    raw = read_data(path)
    legacy, _ = clean(raw, strict=False)
    data, removals = clean(raw)
    summary = {
        "raw_rows": len(raw), "exact_legacy_rows": len(legacy), "clean_rows": len(data),
        "same_membership_as_legacy": data.row_id.equals(legacy.row_id),
        "raw_labels": raw.label.value_counts().to_dict(),
        "clean_labels": data.label.value_counts().to_dict(),
        "categories": data.category.value_counts().to_dict(),
        "removal_reasons": removals.reason.value_counts().to_dict(),
    }
    removals.to_csv(out / "removed_rows.csv", index=False)
    dump(out / "cleaning_summary.json", summary)
    dump(out / "dataset_manifest.json", {
        "source": SOURCE, "research_repository": "https://github.com/joolsa/FakeReviews",
        "acquisition": "User-supplied archive inspected 2026-12-03",
        "revision": "Identified by SHA-256 of supplied CSV",
        "sha256": digest(path), **summary,
        "redistribution": "Dataset bytes and cleaned review text excluded from release",
    })
    return data


def shingles(text):
    return {text[i:i + 5].encode() for i in range(len(text) - 4)}


def related_groups(texts):
    parent = list(range(len(texts)))
    normalized_rows = {}
    sketches = MinHashLSH(threshold=.75, num_perm=128)
    edges = []

    def find(index):
        while index != parent[index]:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def connect(a, b, similarity):
        first, second = sorted([find(a), find(b)])
        parent[second] = first
        edges.append((a, b, similarity))

    for row, raw in enumerate(texts):
        value = normalized(raw)
        if value in normalized_rows:
            connect(row, normalized_rows[value], 1.)
            continue
        normalized_rows[value] = row
        # Exact normalized matches only for short strings or tiny sets.
        grams = shingles(value)
        if len(value) < 20 or len(grams) < 12:
            continue
        sketch = MinHash(num_perm=128, seed=SEED)
        sketch.update_batch(list(grams))
        for prior in sorted(sketches.query(sketch)):
            other = shingles(normalized(texts[prior]))
            similarity = len(grams & other) / len(grams | other)
            if similarity >= .85:
                connect(row, prior, similarity)
        sketches.insert(row, sketch)
    return np.array([find(i) for i in range(len(texts))]), edges

