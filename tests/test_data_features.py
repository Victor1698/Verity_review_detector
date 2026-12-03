import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from src.data import clean, related_groups
from src.features import Profiles, extract, extract_frame


@pytest.mark.parametrize("text", ["", "Hi", "!!!", "Café 👋", "a " * 8000])
def test_feature_edge_cases(text):
    first = extract(text)
    assert list(first) == list(extract("Other text."))
    assert np.isfinite(list(first.values())).all()


def test_feature_definitions():
    values = extract("a a a. b")
    assert values["words"] == 4
    assert values["sentences"] == 2
    assert values["ttr"] == .5
    assert values["yules_k"] == 3750
    assert values["repeated_2gram"] == pytest.approx(1/3)
    assert extract("café 👋")["emoji_density"] > 0
    assert extract("Only one sentence")["less_than_two"] == 1


def test_cleaning_and_stable_ids():
    raw = pd.DataFrame({"text_":[None, " ", "x", "x", "y", "y", "z", "λ"],
                        "label":["OR","OR","CG","OR","CG","CG","bad","OR"]})
    data, removed = clean(raw)
    assert data.row_id.tolist() == [4,7]
    assert removed.reason.tolist() == ["missing_text", "empty_text", "conflicting_labels",
                                       "conflicting_labels", "exact_duplicate", "invalid_label"]


def test_related_groups_and_split():
    base = "This wooden bookshelf came in two parcels and fits the curved wall exactly."
    texts = [base, base + " ", base + "!", "Fragrant soap that leaves no residue.",
             "Blue coat", "Love it", "Awful", "Bright colors", "Easy assembly", "Not for me"]
    group, edges = related_groups(texts)
    assert group[0] == group[1] == group[2]
    assert len(edges) >= 2
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1])
    for a,b in StratifiedGroupKFold(3, shuffle=True, random_state=42).split(texts, y, group):
        assert not set(group[a]) & set(group[b])


def test_profiles_exclude_generated_and_use_global_fallback():
    frame = pd.DataFrame({"text_":["a b c", "a a a", "Never ever", "a b c d"],
                          "category":["Known","Known","Known","Other"],
                          "rating":[5,5,5,None], "y":[0,0,1,0]})
    feats = extract_frame(frame)
    m = Profiles().fit(frame.iloc[:3], feats.iloc[:3], minimum=5)
    a,b, match = m.transform(frame.iloc[[3]], feats.iloc[[3]])
    assert match.profile_size.item() == 2
    assert match.profile.item() == "global"
    assert "words" not in a
    assert np.isfinite(b.to_numpy()).all()

