"""Run fixed-protocol comparative experiments on real benchmark reviews."""
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.data import dump, prepare, related_groups
from src.evaluation import metrics, moderation, paired
from src.models import BASE_MODELS, Benchmark, original_style, word_vectorizer
from src.original import GROUPS


def baseline(data, original, tr, te, seed, models=BASE_MODELS, fast=False, category=True):
    vectorizer = word_vectorizer()
    train_lex = vectorizer.fit_transform(data.text_.iloc[tr])
    test_lex = vectorizer.transform(data.text_.iloc[te])
    fitted, scores = {}, {}
    for name in models:
        model = Benchmark(name, seed, include_category=category).fit(
            data.iloc[tr], original.iloc[tr], (vectorizer, train_lex), fast)
        scores[name] = model.predict(data.iloc[te], original.iloc[te], test_lex)
        fitted[name] = model
    return fitted, scores


def export(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def run_benchmark(args):
    start = perf_counter()
    out = args.out
    data = prepare(args.data, out)
    if args.smoke and len(data) > 1500:
        subset = train_test_split(np.arange(len(data)), train_size=1500,
                                  stratify=data.y, random_state=args.seed)[0]
        data = data.iloc[np.sort(subset)].reset_index(drop=True)
    y = data.y.to_numpy()
    index = np.arange(len(data))
    style = original_style(data)
    tr, te = train_test_split(index, test_size=.2, stratify=y, random_state=args.seed)
    fitted, scores = baseline(data, style, tr, te, args.seed, fast=args.smoke)
    results = [{"model": m, **metrics(y[te], p)} for m, p in scores.items()]
    export(out / "model_metrics.csv", results)
    print("Benchmark models complete", flush=True)
    splits = pd.DataFrame({"row_id": data.row_id, "split": np.where(np.isin(index, te), "test", "train")})
    splits.to_csv(out / "split_indices.csv", index=False)
    prediction = data.iloc[te][["row_id", "y", "category"]].assign(**scores)
    prediction.to_csv(out / "test_predictions.csv", index=False)
    repeats = 150 if args.smoke else 10000
    ci, nominal = paired(y[te], scores["M0"], scores["M4"], repeats)
    print("Paired benchmark statistics complete", flush=True)

    # Stage 2 calibration and policy data are drawn entirely from the benchmark training partition.
    train, tune = train_test_split(tr, test_size=.25, stratify=y[tr], random_state=args.seed)
    cal, policy = train_test_split(tune, test_size=.5, stratify=y[tune], random_state=args.seed)
    from src.policy import fit_policy, evaluate_policy
    deployment = fit_policy(data, style, train, cal, policy, args.seed, args.smoke)
    evaluate_policy(deployment, data.iloc[te], out)
    release = dict(benchmark=fitted, deployment=deployment,
                   version=f"verity-1-{args.seed}" + ("-smoke" if args.smoke else ""))
    joblib.dump(release, args.artifacts / "models.joblib", compress=3)
    import sklearn
    from src.data import digest
    dump(args.artifacts / "model_manifest.json", {
        "version": release["version"], "benchmark_models": list(fitted),
        "deployment": "Calibrated text-only word-TF-IDF and stylometry hybrid",
        "dataset_sha256": digest(args.data), "model_sha256": digest(args.artifacts / "models.joblib"),
        "scikit_learn": sklearn.__version__, "seed": args.seed,
        "trained_rows": {"benchmark": len(tr), "deployment": len(train), "calibration": len(cal),
                         "policy": len(policy), "test": len(te)}, "smoke": args.smoke})
    export(out / "deployment_split.csv", [
        {"row_id": data.row_id.iloc[i], "split": label}
        for label, part in [("train", train), ("calibration", cal), ("policy", policy), ("test", te)]
        for i in part])
    print("Inference bundle saved", flush=True)

    groups, edges = related_groups(data.text_.tolist())
    group_id = data.row_id.iloc[groups].to_numpy()
    export(out / "group_assignments.csv", {"row_id": data.row_id, "group_id": group_id})
    pd.DataFrame([(int(data.row_id.iloc[a]), int(data.row_id.iloc[b]), s) for a,b,s in edges],
                 columns=["left", "right", "jaccard"]).to_csv(out / "group_edges.csv", index=False)
    group_table = pd.crosstab(group_id, y).reindex(columns=[0, 1], fill_value=0)
    group_table.columns = ["original", "generated"]
    group_table["size"] = group_table.sum(axis=1)
    group_table.sort_values("size", ascending=False).rename_axis("group_id").to_csv(out / "group_sizes.csv")
    group_tr, group_te = next(StratifiedGroupKFold(
        5, shuffle=True, random_state=args.seed).split(index, y, group_id))
    assert not set(group_id[group_tr]) & set(group_id[group_te])
    membership = np.isin(index, te)
    dump(out / "group_summary.json", {
        "groups": len(group_table), "non_singleton_groups": int(group_table["size"].gt(1).sum()),
        "reviews_in_non_singleton_groups": int(group_table.loc[group_table["size"].gt(1), "size"].sum()),
        "largest_group": int(group_table["size"].max()), "verified_edges": len(edges),
        "random_cross_partition_edges": sum(bool(membership[a] != membership[b]) for a,b,_ in edges),
        "grouped_cross_partition_edges": 0, "jaccard_threshold": .85,
        "lsh_threshold": .75, "permutations": 128, "shingle_width": 5,
        "limitations": "Candidate retrieval can miss pairs. Connected components can chain."})
    names = ("M0", "M3", "M4")
    _, group_scores = baseline(data, style, group_tr, group_te, args.seed, names, args.smoke)
    export(out / "grouped_evaluation.csv", [
        {"split": split, "model": m, **metrics(y[part], p)}
        for split, part, sm in [("random", te, scores), ("grouped", group_te, group_scores)]
        for m, p in sm.items() if m in names])
    is_group_test = np.isin(index, group_te)
    export(out / "group_split.csv", {"row_id": data.row_id, "group_id": group_id,
                                    "split": np.where(is_group_test, "test", "train")})
    data.iloc[group_te][["row_id", "y"]].assign(
        group_id=group_id[group_te], **group_scores).to_csv(out / "grouped_predictions.csv", index=False)
    random_cluster_ci, _ = paired(y[te], scores["M0"], scores["M4"], repeats, group_id[te])
    group_ci, group_test = paired(y[group_te], group_scores["M0"], group_scores["M4"],
                                  repeats, group_id[group_te])
    export(out / "bootstrap_results.csv", [{"split": split, **row}
           for split, rows in [("random", ci), ("random", random_cluster_ci), ("grouped", group_ci)]
           for row in rows])
    dump(out / "statistical_tests.json", {"random": nominal, "grouped": group_test})
    print("Grouped experiment complete", flush=True)

    scenarios = [{"method": method, "capacity": cap, "volume": 10000, "prevalence": .05,
                  **moderation(y[te], scores["M4"], 10000, .05, cap, random=method == "random",
                               threshold=.5 if method == "threshold" else None)}
                 for method, cap in ([("threshold", 10000)] +
                         [(method, cap) for cap in (0, 100, 300, 500, 1000, 2000)
                          for method in ("ranked", "random")])]
    export(out / "moderation_results.csv", scenarios)
    extended = "skipped by --core-only"
    if not args.core_only:
        extended = "complete"
        robustness(data, style, tr, te, fitted, results, args)
        from src.enhanced import evaluate_enhanced
        evaluate_enhanced(data, style, train, cal, policy, te, args)
    dump(out / "experiment_manifest.json", {
        "seed": args.seed, "dataset_sha256": digest(args.data), "smoke": args.smoke,
        "benchmark": "complete", "grouped": "complete", "paired_uncertainty": "complete",
        "extended": extended, "external": "run separately or pass --external",
        "duration_seconds": round(perf_counter() - start, 1)})


def robustness(data, style, tr, te, fitted, results, args):
    out, seed = args.out, args.seed
    y = data.y.to_numpy()
    base = results[3]
    model = fitted["M3"]
    x = model.matrix(data.iloc[te], style.iloc[te])
    imp = permutation_importance(model.estimator, x, y[te], scoring="roc_auc",
                                 n_repeats=2 if args.smoke else 5, random_state=seed)
    export(out / "permutation_importance.csv", pd.DataFrame({
        "feature": x.columns, "auc_drop": imp.importances_mean, "sd": imp.importances_std,
    }).sort_values("auc_drop", ascending=False))
    ablation = [{"removed_group": "None", "auc_change": 0., **base}]
    for group, cols in GROUPS.items():
        cols = cols + ([c for c in x if c.startswith("cat_")] if group.startswith("Metadata") else [])
        learner = Benchmark("M3", seed, excluded=cols).fit(data.iloc[tr], style.iloc[tr], fast=args.smoke)
        values = metrics(y[te], learner.predict(data.iloc[te], style.iloc[te]))
        ablation.append({"removed_group": group, "model": "M3", "auc_change": values["auc"]-base["auc"], **values})
    export(out / "ablation_results.csv", ablation)
    print("Permutation and ablations complete", flush=True)
    repeats = [{"seed": seed, **r} for r in results]
    membership = []
    for sd in range(seed, seed + (2 if args.smoke else 5)):
        a, b = train_test_split(np.arange(len(data)), test_size=.2, stratify=y, random_state=sd)
        membership.append(pd.DataFrame({"seed": sd, "row_id": data.row_id,
                          "split": np.where(np.isin(np.arange(len(data)), b), "test", "train")}))
        if sd == seed:
            continue
        _, ps = baseline(data, style, a, b, sd, fast=args.smoke)
        repeats.extend({"seed": sd, "model": m, **metrics(y[b], p)} for m, p in ps.items())
        print(f"Repeated split {sd} complete", flush=True)
    export(out / "repeated_split_results.csv", repeats)
    export(out / "repeated_split_membership.csv", pd.concat(membership))
    category_rows = []
    for name in sorted(data.category.dropna().unique()):
        test = data.category.eq(name).to_numpy()
        a, b = np.flatnonzero(~test), np.flatnonzero(test)
        _, ps = baseline(data, style, a, b, seed, ("M0", "M3", "M4"), args.smoke, category=False)
        category_rows.extend({"category": name, "model": m, **metrics(y[b], p)} for m, p in ps.items())
        print(f"Category holdout {name} complete", flush=True)
    export(out / "category_transfer.csv", category_rows)

