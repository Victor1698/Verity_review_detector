import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from streamlit.testing.v1 import AppTest

from src.data import digest
from src.models import original_style
from src.policy import fit_policy

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fixture_app(tmp_path, monkeypatch):
    art = tmp_path / "artifacts"
    art.mkdir()
    monkeypatch.setenv("VERITY_ARTIFACTS", str(art))
    monkeypatch.setenv("VERITY_RESULTS", str(tmp_path/"results"))
    return art, AppTest.from_file(str(ROOT/"app/main.py"), default_timeout=30)


def test_missing_bundle_empty_input_and_missing_results(fixture_app):
    _, app = fixture_app
    app.run()
    assert not app.exception
    app.button[0].click().run()
    assert "Enter review text" in app.error[0].value
    app.text_area[0].input("I tried this on the first day.").run()
    app.button[0].click().run()
    assert "Model unavailable" in app.error[0].value
    app.sidebar.radio[0].set_value("Model Insights").run()
    assert len(app.info) >= 4
    assert not app.exception


def test_real_widget_flow_and_checksum(fixture_app):
    art, app = fixture_app
    raw = pd.DataFrame({"text_": ["I tried this before returning it" if i%2 else
                                   "Sleek and excellent highly recommended device"
                                   for i in range(40)], "y":np.arange(40)%2})
    p = fit_policy(raw, original_style(raw), np.arange(24), np.arange(24,32), np.arange(32,40), 42, True)
    path = art/"models.joblib"
    joblib.dump({"deployment":p, "version":"synthetic fixture"}, path)
    manifest = {"model_sha256":digest(path), "scikit_learn":sklearn.__version__}
    (art/"model_manifest.json").write_text(json.dumps(manifest))
    app.run()
    app.button[1].click().run()
    app.button[0].click().run()
    assert len(app.metric) == 4
    assert not app.exception
    app.button[2].click().run()
    path.write_bytes(b"invalid")
    app.text_area[0].input("I tried this before I returned it.").run()
    app.button[0].click().run()
    assert "checksum" in app.error[0].value

