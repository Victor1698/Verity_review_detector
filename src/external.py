"""Evaluate a modern generator under source blocking using publisher row identifiers."""
import json

import joblib
import pandas as pd

from src.data import clean, digest, dump, normalized, read_data
from src.evaluation import metrics
from src.policy import score_reviews


def run_external(args):
    out = args.out
    path = out / "external_overlap_report.json"
    if args.external is None or args.external_source is None:
        dump(path, {"status": "blocked", "reason": "Requires raw generations and exact publisher source CSV"})
        print("External evaluation requires --external and --external-source")
        return
    publisher = read_data(args.external_source)
    raw = read_data(args.data)
    benchmark, _ = clean(raw)
    generated = read_data(args.external)
    if not {"src_idx", "gen_model"}.issubset(generated):
        raise ValueError("Raw external file must include src_idx and gen_model")
    source_index = pd.to_numeric(generated.src_idx, errors="raise")
    if source_index.isna().any() or (source_index % 1 != 0).any() or not source_index.between(0, len(publisher)-1).all():
        raise ValueError("External source IDs must index the exact publisher source CSV")
    real = publisher.iloc[source_index.astype(int)].reset_index(drop=True)
    generated = generated.reset_index(drop=True)
    for column in ("category", "rating"):
        if not real[column].equals(generated[column].astype(real[column].dtype)):
            raise ValueError(f"External source metadata mismatch in {column}")
    if not real.label.eq("OR").all() or not generated.label.eq("CG").all():
        raise ValueError("Unexpected original or generator label for source pairs")

    split = pd.read_csv(out / "split_indices.csv")
    manifest = json.loads((args.artifacts / "model_manifest.json").read_text())
    if manifest["dataset_sha256"] != digest(args.data):
        raise ValueError("Primary dataset differs from the frozen training manifest")
    training = benchmark.loc[benchmark.row_id.isin(split.loc[split.split.eq("train"), "row_id"])]
    known = set(training.text_.map(normalized))
    source_keys = real.text_.map(normalized)
    match_known = source_keys.isin(known)
    generated_keys = generated.text_.map(normalized)
    generated_known = generated_keys.isin(known)
    allowed = ~match_known & ~generated_known
    # When the publisher source is the same CSV, also block every detected
    # approximate group touching any fitting, calibration or policy review.
    same_raw = digest(args.data) == digest(args.external_source)
    if not same_raw:
        dump(path, {"status": "blocked", "reason": "Publisher source SHA-256 differs from the benchmark; "
                    "approximate source mapping is required", "source_matches_training": int(match_known.sum())})
        return
    group = pd.read_csv(out / "group_assignments.csv").set_index("row_id").group_id
    train_groups = set(group.reindex(training.row_id).dropna())
    unmatched = ~source_index.isin(group.index)
    relative = source_index.map(group).isin(train_groups)
    allowed &= ~relative & ~unmatched
    # Remove repeated human or generated texts and cross-class exact collisions.
    cross = generated_keys.isin(set(source_keys))
    allowed &= ~cross & ~source_keys.duplicated() & ~generated_keys.duplicated()
    report = dict(status="complete" if allowed.any() else "blocked",
                  experiment="related-source generator transfer", independent=False,
                  external_sha256=digest(args.external), publisher_source_sha256=digest(args.external_source),
                  raw_pairs=len(generated), normalized_source_matches_training=int(match_known.sum()),
                  normalized_generated_matches_training=int(generated_known.sum()),
                  sources_in_training_groups=int(relative.sum()), sources_missing_group=int(unmatched.sum()),
                  cross_label_overlap=int(cross.sum()), eligible_pairs=int(allowed.sum()),
                  limitation="Source grouping and exact generated-text overlap checked against training. "
                  "No approximate cross-dataset scan on generated text. GPT-2 source-family IDs are unavailable.")
    report["publisher_dataset_card"] = "https://huggingface.co/datasets/Flowerly/modern-fake-reviews"
    report["publisher_commit"] = "a1a77c419a59658f6cf06ea5c27e4f0bdab25229"
    dump(path, report)
    experiment = out / "experiment_manifest.json"
    if experiment.exists():
        current = json.loads(experiment.read_text(encoding="utf-8"))
        current["external"] = report["status"]
        dump(experiment, current)
    if not allowed.any():
        print("No external pairs passed the source overlap filters")
        return
    originals = real.loc[allowed].assign(y=0, source_id=source_index[allowed], generator=generated.loc[allowed].gen_model)
    modern = generated.loc[allowed].assign(y=1, source_id=source_index[allowed], generator=generated.loc[allowed].gen_model)
    test = pd.concat([originals, modern], ignore_index=True)
    bundle = joblib.load(args.artifacts / "models.joblib")
    scores = {name: model.predict(test) for name, model in bundle["benchmark"].items()}
    policy = score_reviews(bundle["deployment"], test)
    scores["deployment"] = policy.score.to_numpy()
    feature_path = args.artifacts / "enhanced.joblib"
    if feature_path.exists():
        from src.enhanced import score_enhanced
        scores.update(score_enhanced(joblib.load(feature_path), test))
    pred = test[["source_id", "y", "generator"]].assign(**scores)
    pred.to_csv(out / "external_predictions.csv", index=False)
    rows = [{"generator": g, "model": name, **metrics(f.y, f[name])}
            for g, f in pred.groupby("generator") for name in scores]
    pd.DataFrame(rows).to_csv(out / "generator_transfer.csv", index=False)
    print(f"External evaluation complete on {int(allowed.sum())} related-source pairs")

