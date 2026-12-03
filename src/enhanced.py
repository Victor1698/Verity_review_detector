"""Controlled length/context experiments and calibrated enhanced fusion."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from scipy import sparse

from src.evaluation import metrics
from src.features import Profiles, SELECTED, extract_frame, length_bin
from src.models import original_style
from src.policy import calibrated, fit_sigmoid

NAMES = ("F0", "F1", "F2", "F3")
BINS = ("0–20", "21–50", "51–100", "101–200", "201+")


def frame_variants(frame, full, original, profiles):
    f2, f3, _ = profiles.transform(frame, full)
    return dict(F0=original, F1=full, F2=f2, F3=f3)


def crossfit(train, features, seed, minimum):
    adjustments, contexts = [], []
    for fit, transform in StratifiedKFold(5, shuffle=True, random_state=seed).split(train, train.y):
        profile = Profiles().fit(train.iloc[fit], features.iloc[fit], minimum)
        a, b, _ = profile.transform(train.iloc[transform], features.iloc[transform])
        adjustments.append(a)
        contexts.append(b)
    return [pd.concat(parts).loc[train.index] for parts in (adjustments, contexts)]


def lexical(bundle, text):
    return sparse.hstack([model.transform(text) for model in bundle["vectors"]], format="csr")


def score_enhanced(bundle, frame):
    full = extract_frame(frame)
    variants = frame_variants(frame, full, original_style(frame), bundle["profiles"])
    scores = {k: m.predict_proba(variants[k])[:, 1] for k, m in bundle["styles"].items()}
    scores["M6"] = bundle["lexical"].predict_proba(lexical(bundle, frame.text_))[:, 1]
    style = calibrated(bundle["cal_style"], scores[bundle["style_name"]])
    lex = calibrated(bundle["cal_lex"], scores["M6"])
    scores["M7"] = bundle["weight"] * style + (1-bundle["weight"]) * lex
    return scores


def evaluate_enhanced(data, original, train, cal, policy, test, args):
    print("Extracting enhanced features", flush=True)
    full = extract_frame(data)
    raw = data.iloc[train]
    minimum = 15 if args.smoke else 50
    profiles = Profiles().fit(raw, full.iloc[train], minimum)
    a, b = crossfit(raw, full.iloc[train], args.seed, minimum)
    train_matrices = dict(F0=original.iloc[train], F1=full.iloc[train], F2=a, F3=b)
    models = {k: HistGradientBoostingClassifier(max_iter=50 if args.smoke else 300,
        learning_rate=.08, l2_regularization=.1, random_state=args.seed).fit(x, raw.y)
        for k, x in train_matrices.items()}
    # Metadata-assisted F1 uses training-only category vocabulary and explicit missingness.
    categories = sorted(raw.category.dropna().unique())
    def metadata_variant(frame, features):
        x = features.copy()
        rating = pd.to_numeric(frame.rating, errors="coerce")
        x["rating"] = rating
        x["rating_missing"] = rating.isna().astype(float)
        x["rating_extreme"] = rating.isin([1, 5]).astype(float)
        x["rating_sentiment_gap"] = (rating-3)/2 - x.compound
        x["category_missing_or_unknown"] = (~frame.category.isin(categories)).astype(float)
        for category in categories:
            x["category_"+category] = frame.category.eq(category).astype(float)
        return x
    meta = HistGradientBoostingClassifier(max_iter=50 if args.smoke else 300,
        learning_rate=.08, l2_regularization=.1, random_state=args.seed).fit(
            metadata_variant(raw, full.iloc[train]), raw.y)
    # Character vocabulary uses bounded term collection on CPU.
    vectors = [TfidfVectorizer(analyzer=analyzer, ngram_range=span, min_df=3, max_df=.98,
                sublinear_tf=True, lowercase=lower, dtype=np.float32,
                max_features=5000 if args.smoke else 40000)
               for analyzer, span, lower in (("word", (1, 2), True), ("char", (3, 5), False))]
    x = sparse.hstack([v.fit_transform(raw.text_) for v in vectors], format="csr")
    lr = LogisticRegression(C=2, solver="liblinear", max_iter=2000, random_state=args.seed).fit(x, raw.y)
    def raw_scores(part):
        frame = data.iloc[part]
        mats = frame_variants(frame, full.iloc[part], original.iloc[part], profiles)
        return ({k: m.predict_proba(mats[k])[:, 1] for k, m in models.items()},
                lr.predict_proba(lexical({"vectors":vectors}, frame.text_))[:, 1])
    styles_cal, lex_cal = raw_scores(cal)
    styles_policy, lex_policy = raw_scores(policy)
    cal_styles = {k: fit_sigmoid(p, data.y.iloc[cal]) for k,p in styles_cal.items()}
    style_name = min(("F1", "F2", "F3"), key=lambda k: log_loss(
        data.y.iloc[policy], calibrated(cal_styles[k], styles_policy[k])))
    cal_lex = fit_sigmoid(lex_cal, data.y.iloc[cal])
    sc = calibrated(cal_styles[style_name], styles_policy[style_name])
    le = calibrated(cal_lex, lex_policy)
    weight = float(min(np.linspace(0,1,21),
                       key=lambda w: log_loss(data.y.iloc[policy], w*sc+(1-w)*le)))
    bundle = dict(profiles=profiles, styles=models, vectors=vectors, lexical=lr,
                  style_name=style_name, cal_style=cal_styles[style_name], cal_lex=cal_lex, weight=weight)
    joblib.dump(bundle, args.artifacts / "enhanced.joblib", compress=3)

    scores, p_lexical = raw_scores(test)
    scores["M5a"] = scores["F1"]
    scores["M5b"] = scores["F2"]
    scores["M5c"] = scores["F3"]
    scores["M5a_metadata"] = meta.predict_proba(metadata_variant(data.iloc[test], full.iloc[test]))[:, 1]
    scores["M6"] = p_lexical
    scores["M7"] = weight*calibrated(cal_styles[style_name], scores[style_name]) + (1-weight)*calibrated(cal_lex, p_lexical)
    heldout = data.iloc[test]
    heldout[["row_id","y"]].assign(**scores).to_csv(args.out/"enhanced_predictions.csv", index=False)
    rows = [{"model": k, **metrics(heldout.y,p)} for k,p in scores.items()]
    pd.DataFrame(rows).to_csv(args.out/"enhanced_metrics.csv", index=False)
    y = heldout.y.to_numpy()
    words = full.words.iloc[test].to_numpy()
    bounds = length_bin(words)
    rng = np.random.default_rng(args.seed)
    matched = []
    # Match class counts within exact word counts, yielding identical length marginals.
    for n in np.unique(words):
        classes = [np.flatnonzero((words == n) & (y == v)) for v in (0,1)]
        count = min(map(len, classes))
        for ids in classes:
            matched.extend(rng.choice(ids, size=count, replace=False))
    masks = {"full":np.arange(len(test)), "exact length matched":np.array(sorted(matched),dtype=int)}
    masks.update({name: np.flatnonzero(bounds == i) for i,name in enumerate(BINS)})
    pd.DataFrame([{"subset": subset, "model": k, **metrics(y[positions], scores[k][positions])}
                  for subset, positions in masks.items() if len(positions) for k in NAMES]
                ).to_csv(args.out/"length_control_results.csv", index=False)
    pd.DataFrame({"row_id":heldout.row_id, "words":words, "matched":np.isin(np.arange(len(y)),matched)}
                ).to_csv(args.out/"length_matching_membership.csv",index=False)
    _,_,matches = profiles.transform(heldout, full.iloc[test])
    matches.assign(row_id=heldout.row_id).to_csv(args.out/"context_profile_assignments.csv",index=False)
    pd.DataFrame([{"model": k, **metrics(y,scores[k])} for k in ("F1","F2","F3")]
                ).to_csv(args.out/"context_feature_results.csv",index=False)
    from src.data import dump, digest
    dump(args.artifacts/"enhanced_manifest.json", {"style":style_name,"style_weight":weight,
        "profile_minimum":minimum, "reference_features":SELECTED, "out_of_fold":5,
        "model_sha256":digest(args.artifacts/"enhanced.joblib"),"seed":args.seed})
    print("Enhanced experiments complete", flush=True)

