"""Local Streamlit dashboard for the frozen VERITY experiment."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "3")

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data import digest
from src.evaluation import moderation
from src.policy import contributions, score_reviews

RESULTS = Path(os.environ.get("VERITY_RESULTS", ROOT / "results"))
ARTIFACTS = Path(os.environ.get("VERITY_ARTIFACTS", ROOT / "artifacts"))
SAMPLE = ("I bought this for my kitchen shelf. It took about ten minutes to put together, "
          "and one screw was tighter than the rest. It holds my jars without wobbling.")
MAX_CHARS = 20000


@st.cache_data
def csv_result(path, modified):
    return pd.read_csv(path)


def result(name):
    path = RESULTS / name
    return csv_result(path, path.stat().st_mtime_ns) if path.is_file() else None


@st.cache_resource
def load_bundle(path, modified, expected_hash):
    if digest(path) != expected_hash:
        raise ValueError("Artifact checksum differs from its manifest")
    return joblib.load(path)


def bundle():
    try:
        path = ARTIFACTS / "models.joblib"
        manifest = json.loads((ARTIFACTS / "model_manifest.json").read_text(encoding="utf-8"))
        import sklearn
        if manifest["scikit_learn"] != sklearn.__version__:
            raise ValueError(f"Artifact requires scikit-learn {manifest['scikit_learn']}")
        return load_bundle(path, path.stat().st_mtime_ns, manifest["model_sha256"])
    except Exception as exc:
        st.error(f"Model unavailable. {exc}")
        st.caption("Install the locked environment and regenerate the local bundle with python run.py train.")


def sample():
    st.session_state.review = SAMPLE
    st.session_state.pop("analysis", None)


def clear():
    st.session_state.review = ""
    st.session_state.pop("analysis", None)


def validate(text):
    return isinstance(text, str) and bool(text.strip()) and len(text) <= MAX_CHARS


def plot(data, x, y, color=None, title=None):
    fig = px.line(data, x=x, y=y, color=color, title=title,
                  color_discrete_sequence=["#635353", "#787d73", "#9b6b59", "#475b6b", "#987d45"])
    fig.update_layout(paper_bgcolor="#F8F8EE", plot_bgcolor="#F8F8EE",
                      font_color="#403737", margin=dict(l=12, r=12, t=45, b=12))
    st.plotly_chart(fig, width="stretch")


def show_table(file, label):
    st.subheader(label)
    data = result(file)
    if data is None:
        st.info("This experiment has no completed result in the selected results folder.")
        return
    st.dataframe(data, hide_index=True, width="stretch")


def review_analysis():
    st.title("Analyse a review")
    st.write("Assess whether an English product review resembles generated text in the benchmark.")
    editor, guidance = st.columns([2.4, 1])
    with editor:
        text = st.text_area("Review text", key="review", height=210, max_chars=MAX_CHARS,
                            placeholder="Paste the full review here…")
        meta = result("test_predictions.csv")
        categories = sorted(meta.category.dropna().unique()) if meta is not None else []
        a, b = st.columns(2)
        category = a.selectbox("Product category · optional", ["Unspecified", *categories])
        rating = b.selectbox("Star rating · optional", ["Unspecified", 1, 2, 3, 4, 5])
        actions = st.columns([1, 1, 1, 2])
        go = actions[0].button("Analyse review", type="primary")
        actions[1].button("Use sample", on_click=sample)
        actions[2].button("Clear", on_click=clear)
    with guidance:
        st.markdown("#### Human review")
        st.write("The authorship assessment supports inspection and carries no determination of fraud or truthfulness.")
        st.caption("Category and rating inform the optional contextual comparison. The live classifier uses review text.")
    if go:
        st.session_state.pop("analysis", None)
        if not validate(text):
            st.error("Enter review text before analysing.")
        elif model := bundle():
            frame = pd.DataFrame({"text_":[text],
                "category":[None if category == "Unspecified" else category],
                "rating":[None if rating == "Unspecified" else rating]})
            p = score_reviews(model["deployment"], frame).iloc[0].to_dict()
            st.session_state.analysis = (p, contributions(model["deployment"], frame), frame,
                                         model["version"])
    if "analysis" not in st.session_state:
        return
    p, explanation, frame, version = st.session_state.analysis
    if text != frame.text_.iloc[0]:
        st.info("The review text changed. Run analysis to refresh the assessment.")
        return
    st.divider()
    st.subheader(p["assessment"])
    if p["reason"]:
        st.write(p["reason"].replace("; ", " · "))
    cols = st.columns(4)
    for col, label, key in zip(cols, ["Combined score","Lexical","Stylometry","Disagreement"],
                              ["score","lexical","style","disagreement"]):
        col.metric(label, f"{p[key]:.1%}")
    st.write("Human inspection priority increases with the combined score. Apply your queue capacity and review available evidence.")
    st.caption(f"{version} · Moderation scores reflect the GPT-2 benchmark and may shift on newer generators.")
    with st.expander("Review-level feature contributions"):
        st.write("Coefficient × active feature in each uncalibrated branch’s log-odds. Positive values support the generated label.")
        st.dataframe(explanation, hide_index=True)
    with st.expander("Original-review reference comparison"):
        path = ARTIFACTS / "enhanced.joblib"
        if path.exists():
            from src.features import SELECTED, extract_frame
            try:
                manifest = json.loads((ARTIFACTS / "enhanced_manifest.json").read_text())
                enhanced = load_bundle(path, path.stat().st_mtime_ns, manifest["model_sha256"])
                features = extract_frame(frame)
                _, context, selected = enhanced["profiles"].transform(frame, features)
                st.caption(f"Reference {selected.profile.iloc[0]} · {selected.profile_size.iloc[0]} training originals")
                st.dataframe(pd.DataFrame({"feature": SELECTED, "observed":features[SELECTED].iloc[0].to_numpy(),
                    "robust_deviation": context[["reference_z_"+c for c in SELECTED]].iloc[0].to_numpy()}),
                    hide_index=True)
            except Exception as exc:
                st.info(f"Reference comparison unavailable. {exc}")
        else:
            st.info("Run the extended experiments to build training reference profiles.")


def batch_results(frame, column, model):
    valid = frame[column].map(validate)
    values = frame.loc[valid, [column]].rename(columns={column:"text_"})
    scores = score_reviews(model, values) if len(values) else pd.DataFrame(index=values.index)
    joined = pd.DataFrame(index=frame.index).join(scores).rename_axis("input_row")
    joined["status"] = np.where(valid, "Scored", "Invalid text")
    return joined.reset_index()


def batch():
    st.title("Batch analysis")
    st.write("Score review text from a CSV and download results in inspection order.")
    file = st.file_uploader("Upload a UTF-8 CSV", type=["csv"])
    limit = st.number_input("Maximum rows per batch", 1, 10000, 2000)
    if file is None:
        return
    try:
        data = pd.read_csv(file, nrows=limit + 1)
        if len(data) > limit:
            st.error(f"Upload at most {limit:,} rows or raise the limit.")
            return
    except (ValueError, UnicodeError) as exc:
        st.error(f"Could not read the CSV. {exc}")
        return
    if data.empty:
        st.info("The uploaded CSV has no data rows.")
        return
    column = st.selectbox("Review text column", data.columns,
                          index=list(data.columns).index("text_") if "text_" in data else 0)
    token = (file.file_id, column, int(limit))
    if st.button("Score batch", type="primary") and (model := bundle()):
        bar = st.progress(0., "Scoring reviews")
        rows = []
        for i in range(0, len(data), 250):
            rows.append(batch_results(data.iloc[i:i+250], column, model["deployment"]))
            bar.progress(min(1., (i+250)/len(data)), "Scoring reviews")
        scored = pd.concat(rows, ignore_index=True)
        if "score" in scored:
            scored = scored.sort_values("score", ascending=False, kind="stable")
            scored["inspection_rank"] = pd.array(
                [i+1 if pd.notna(v) else pd.NA for i,v in enumerate(scored.score)], dtype="Int64")
        st.session_state.batch = token, scored
    if "batch" in st.session_state and st.session_state.batch[0] == token:
        scoped = st.session_state.batch[1]
        column = "assessment" if "assessment" in scoped else "status"
        choices = scoped[column].dropna().unique().tolist()
        chosen = st.multiselect("Filter assessment", choices)
        visible = scoped[scoped[column].isin(chosen)] if chosen else scoped
        st.dataframe(visible, hide_index=True)
        st.download_button("Download batch results", visible.to_csv(index=False), "verity_batch.csv", "text/csv")


def insights():
    st.title("Model insights")
    st.write("Measured results from the common seed-42 held-out benchmark split.")
    show_table("model_metrics.csv", "Original benchmark models")
    show_table("enhanced_metrics.csv", "Enhanced models")
    data = result("test_predictions.csv")
    if data is not None:
        series = []
        pr = []
        for model in ("M0", "M1", "M2", "M3", "M4"):
            x, y, _ = roc_curve(data.y, data[model])
            series.append(pd.DataFrame({"False-positive rate":x,"True-positive rate":y,"Model":model}))
            p, r, _ = precision_recall_curve(data.y, data[model])
            pr.append(pd.DataFrame({"Recall":r,"Precision":p,"Model":model}))
        a, b = st.columns(2)
        with a:
            plot(pd.concat(series), "False-positive rate", "True-positive rate", "Model", "ROC curves")
        with b:
            plot(pd.concat(pr), "Recall", "Precision", "Model", "Precision–recall curves")
        selected = st.selectbox("Confusion matrix model", ["M0","M1","M2","M3","M4"])
        cm = pd.crosstab(data.y, (data[selected]>=.5).astype(int), rownames=["Observed"], colnames=["Predicted"])
        st.dataframe(cm)
    show_table("calibration_results.csv", "Calibration")
    show_table("bootstrap_results.csv", "Paired M4 − M0 confidence intervals")
    if (RESULTS / "statistical_tests.json").is_file():
        with st.expander("Paired McNemar comparison"):
            st.json(json.loads((RESULTS / "statistical_tests.json").read_text()))
    show_table("ablation_results.csv", "Original stylometric feature ablation")
    show_table("permutation_importance.csv", "Permutation importance")


def robustness():
    st.title("Robustness laboratory")
    st.write("Compare changes in product category, related-text grouping, review length and generator.")
    tabs = st.tabs(["Related text","Product category","Length and context","Modern generator","Uncertainty"])
    with tabs[0]:
        show_table("grouped_evaluation.csv", "Random and grouped holdouts")
    with tabs[1]:
        show_table("category_transfer.csv", "Leave-one-category-out")
    with tabs[2]:
        show_table("length_control_results.csv", "Length controls")
        show_table("context_feature_results.csv", "Context-relative features")
    with tabs[3]:
        st.caption("DeepSeek uses the same review source pool. Eligible pairs exclude detected benchmark training-source overlap.")
        show_table("generator_transfer.csv", "Related-source generator transfer")
    with tabs[4]:
        p = result("uncertainty_results.csv")
        if p is not None:
            plot(p, "coverage", "risk", "method", "Selective risk")
        show_table("disagreement_results.csv", "Disagreement and observed error")


def planner():
    st.title("Moderation planner")
    st.write("Estimate daily inspection workload using held-out M4 scores and your assumed review mix.")
    actual = result("test_predictions.csv")
    if actual is None:
        st.info("Benchmark predictions are required. Run python run.py train.")
        return
    st.caption(f"Measured reference · {len(actual):,} held-out reviews · {actual.y.mean():.1%} generated label")
    a, b, c = st.columns(3)
    volume = a.number_input("Daily review volume", 0, 1_000_000, 10000, 100)
    prevalence = b.slider("Assumed generated-review prevalence", 0., 1., .05, .01)
    minutes = c.number_input("Minutes per inspection", 0., 60., 2.)
    mode = st.radio("Queue rule", ["Capacity", "Score threshold"], horizontal=True)
    if mode == "Capacity":
        capacity = st.number_input("Reviews available to inspect", 0, max(1, volume), min(500, volume))
        threshold = None
    else:
        threshold = st.slider("Minimum score", 0., 1., .5, .01)
        capacity = volume
    with st.expander("Cost assumptions"):
        a, b, c = st.columns(3)
        costs = [x.number_input(label, min_value=0., step=.25) for x,label in zip((a,b,c),
            ["Per inspection", "Additional false alert", "Per missed generated review"])]
    summary = moderation(actual.y, actual.M4, volume, prevalence, capacity, minutes, *costs,
                         threshold=threshold)
    random = moderation(actual.y, actual.M4, volume, prevalence, summary["inspected"], minutes,
                        *costs, random=True)
    a, b, c, d = st.columns(4)
    for col, label, key in zip((a,b,c,d), ("Inspections","Detected","False alerts","Missed"),
                             ("inspected","detected","false_alerts","missed")):
        col.metric(label, f"{summary[key]:,.1f}")
    rows = pd.DataFrame([{"scenario":mode, **summary}, {"scenario":"Random, same workload", **random}])
    st.dataframe(rows, hide_index=True)
    st.download_button("Download scenario", rows.assign(volume=volume, prevalence=prevalence,
        inspection_minutes=minutes, capacity=capacity, threshold=threshold,
        inspection_cost=costs[0], false_alert_cost=costs[1], missed_cost=costs[2]).to_csv(index=False),
        "verity_scenario.csv", "text/csv")
    st.caption("Expected counts use reweighted benchmark score distributions. Transportability to a live platform is unmeasured.")


def methodology():
    st.title("Methodology")
    st.markdown("""
VERITY studies lexical and stylometric differences between original and computer-generated product reviews.
The Salminen benchmark pairs original Amazon reviews with a GPT-2-generated class.

#### Training and evaluation

The original benchmark uses a shared stratified 80/20 holdout. Vocabulary, scaling and categories are fitted on the training rows. The live text-only hybrid fits its branches, calibration and decision rules on separate partitions of the benchmark training set.

The robustness experiments group verified character-shingle matches, compare feature variants at matched lengths and estimate contextual deviations against original training reviews. Paired bootstrap intervals quantify the held-out M4–M0 difference.

#### Moderation scope

The generated-text label measures benchmark authorship, with no verified fraud outcome. Human reviewers should corroborate evidence before taking action. Product-category transfer and related-source DeepSeek transfer measure different kinds of distribution shift.

#### Reproduce this release

Run `python run.py all --data PATH` from the project directory. See the README for pinned dependencies, external data provenance and publication status.
""")
    manifest = ARTIFACTS / "model_manifest.json"
    if manifest.is_file():
        st.json(json.loads(manifest.read_text()), expanded=False)
    st.markdown("[Salminen et al. research article](https://doi.org/10.1016/j.jretconser.2021.102771) · "
                "[Primary dataset](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset) · "
                "[Modern-generator provenance](https://huggingface.co/datasets/Flowerly/modern-fake-reviews)")


st.set_page_config(page_title="VERITY · Review Intelligence", page_icon="V", layout="wide")
st.markdown("<style>" + (ROOT / "app" / "styles.css").read_text(encoding="utf-8") + "</style>",
            unsafe_allow_html=True)
st.markdown('<div class="verity-masthead"><span class="verity-wordmark">VERITY</span>'
            '<span class="verity-caption">Review Intelligence &amp; Moderation</span></div>',
            unsafe_allow_html=True)
pages = {"Analyse Review":review_analysis, "Batch Analysis":batch, "Model Insights":insights,
         "Robustness Laboratory":robustness, "Moderation Planner":planner, "Methodology":methodology}
st.sidebar.markdown("### VERITY")
page = st.sidebar.radio("Workspace", list(pages), label_visibility="collapsed")
# st.sidebar.caption("Research project 19A-V2")
pages[page]()

