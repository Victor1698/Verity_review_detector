#!/usr/bin/env python3
"""Fake (GPT-2 generated) review detection: stylometric features vs TF-IDF.

Usage:
    python fake_review_pipeline.py --data "data/fake reviews dataset.csv" --out results

Writes to --out:
    cleaned_reviews.csv, split_indices.csv, stats.json, stats.tex,
    metrics_main.csv, ablation.csv, permutation_importance.csv, cross_category.csv,
    table_perf.tex, table_ablation.tex, table_crosscat.tex, fig_roc.pdf, fig_importance.pdf
The LaTeX report (main.tex) \\input's the .tex files and figures automatically.
All models share ONE stratified 80/20 split (seed 42); indices are saved.
"""
import argparse, json, re, os
from collections import Counter
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FIRST_PERSON = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours",
                "ourselves", "i'm", "i've", "i'd", "i'll"}
INTENSIFIERS = {"very", "really", "extremely", "absolutely", "totally", "so", "highly",
                "incredibly", "truly", "definitely", "completely", "super", "quite",
                "especially", "perfectly", "amazingly"}
WORD_RE = re.compile(r"[A-Za-z']+")
SENT_RE = re.compile(r"(?<=[.!?])\s+")

GROUPS = {
    "Lexical diversity": ["ttr", "hapax_ratio", "yules_k", "rep_bigram_ratio"],
    "Length / syntax": ["n_chars", "n_words", "n_sents", "mean_word_len",
                        "mean_sent_len", "std_sent_len"],
    "Punctuation / orthography": ["comma_r", "period_r", "excl_r", "quest_r",
                                  "upper_r", "digit_r", "nonalnum_r"],
    "Function words / style": ["stop_r", "first_person_r", "intensifier_r"],
    "Readability": ["flesch"],
    "Metadata (rating, category)": ["rating", "extreme_rating"],  # + category dummies
}


def syllables(word):
    return max(1, len(re.findall(r"[aeiouy]+", word.lower())))


def text_features(text):
    t = str(text)
    n_chars = max(len(t), 1)
    words = WORD_RE.findall(t.lower())
    n_words = max(len(words), 1)
    sents = [s for s in SENT_RE.split(t.strip()) if s.strip()] or [t]
    sent_lens = [len(WORD_RE.findall(s)) for s in sents]
    counts = Counter(words)
    v1 = sum(1 for c in counts.values() if c == 1)
    freq_of_freq = Counter(counts.values())
    yules = 1e4 * (sum(i * i * v for i, v in freq_of_freq.items()) - n_words) / (n_words ** 2)
    bigrams = list(zip(words, words[1:]))
    rep_bi = 1 - len(set(bigrams)) / len(bigrams) if bigrams else 0.0
    syl = sum(syllables(w) for w in words)
    flesch = 206.835 - 1.015 * (n_words / len(sents)) - 84.6 * (syl / n_words)
    return {
        "n_chars": len(t), "n_words": len(words), "n_sents": len(sents),
        "mean_word_len": np.mean([len(w) for w in words]) if words else 0.0,
        "mean_sent_len": float(np.mean(sent_lens)), "std_sent_len": float(np.std(sent_lens)),
        "ttr": len(counts) / n_words, "hapax_ratio": v1 / n_words,
        "yules_k": yules, "rep_bigram_ratio": rep_bi,
        "comma_r": t.count(",") / n_chars, "period_r": t.count(".") / n_chars,
        "excl_r": t.count("!") / n_chars, "quest_r": t.count("?") / n_chars,
        "upper_r": sum(c.isupper() for c in t) / n_chars,
        "digit_r": sum(c.isdigit() for c in t) / n_chars,
        "nonalnum_r": sum((not c.isalnum()) and (not c.isspace()) for c in t) / n_chars,
        "stop_r": sum(w in ENGLISH_STOP_WORDS for w in words) / n_words,
        "first_person_r": sum(w in FIRST_PERSON for w in words) / n_words,
        "intensifier_r": sum(w in INTENSIFIERS for w in words) / n_words,
        "flesch": flesch,
    }


def build_features(df):
    feats = pd.DataFrame([text_features(t) for t in df["text_"]], index=df.index)
    feats["rating"] = df["rating"].astype(float).values
    feats["extreme_rating"] = feats["rating"].isin([1.0, 5.0]).astype(float)
    cats = pd.get_dummies(df["category"], prefix="cat", dtype=float)
    return pd.concat([feats, cats], axis=1)


def metrics(y, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return {"acc": 100 * accuracy_score(y, pred), "prec": precision_score(y, pred, zero_division=0),
            "rec": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "auc": roc_auc_score(y, prob)}


def fit_predict(name, tr, te, X, y, texts, cols_style, seed):
    """Fit model `name` on index tr and return test-set probabilities for index te."""
    ytr = y[tr]
    if name == "M0":
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        A, B = vec.fit_transform(texts[tr]), vec.transform(texts[te])
        clf = LogisticRegression(C=2, max_iter=2000, random_state=seed).fit(A, ytr)
        return clf.predict_proba(B)[:, 1]
    Xs = X[cols_style]
    if name in ("M1", "M4"):
        sc = StandardScaler().fit(Xs.iloc[tr])
        A, B = sc.transform(Xs.iloc[tr]), sc.transform(Xs.iloc[te])
        if name == "M4":
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            A = sparse.hstack([vec.fit_transform(texts[tr]), sparse.csr_matrix(A)]).tocsr()
            B = sparse.hstack([vec.transform(texts[te]), sparse.csr_matrix(B)]).tocsr()
            clf = LogisticRegression(C=2, max_iter=3000, random_state=seed).fit(A, ytr)
        else:
            clf = LogisticRegression(max_iter=2000, random_state=seed).fit(A, ytr)
        return clf.predict_proba(B)[:, 1]
    if name == "M2":
        clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
    else:  # M3
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=seed)
    clf.fit(Xs.iloc[tr], ytr)
    return clf.predict_proba(Xs.iloc[te])[:, 1]


def f2(x, d=3):
    return f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--repeats", type=int, default=5,
                    help="number of repeated stratified splits (seeds seed..seed+repeats-1)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seed = a.seed

    # ---------- cleaning ----------
    raw = pd.read_csv(a.data)
    n_raw = len(raw)
    df = raw.dropna(subset=["text_", "label"]).copy()
    n_after_missing = len(df)
    df["text_"] = df["text_"].astype(str)
    # texts that appear under BOTH labels are ambiguous -> drop every copy
    lab_per_text = df.groupby("text_")["label"].nunique()
    conflict = set(lab_per_text[lab_per_text > 1].index)
    df = df[~df["text_"].isin(conflict)]
    df = df.drop_duplicates(subset="text_", keep="first").reset_index(drop=True)
    n_clean = len(df)
    df["y"] = (df["label"] == "CG").astype(int)
    df.to_csv(os.path.join(a.out, "cleaned_reviews.csv"), index=False)

    # ---------- features & ONE shared split ----------
    X = build_features(df)
    y = df["y"].values
    texts = df["text_"].values
    idx = np.arange(n_clean)
    tr, te = train_test_split(idx, test_size=a.test_size, stratify=y, random_state=seed)
    pd.DataFrame({"index": np.r_[tr, te],
                  "split": ["train"] * len(tr) + ["test"] * len(te)}).to_csv(
        os.path.join(a.out, "split_indices.csv"), index=False)
    cat_cols = [c for c in X.columns if c.startswith("cat_")]
    num_cols = [c for c in X.columns if c not in cat_cols]
    style_cols = list(X.columns)
    group_cols = {g: list(cols) + (cat_cols if g.startswith("Metadata") else [])
                  for g, cols in GROUPS.items()}

    stats = {"n_raw": n_raw, "n_after_missing": n_after_missing,
             "n_conflicting_texts": len(conflict), "n_clean": n_clean,
             "n_cg": int(y.sum()), "n_or": int((1 - y).sum()),
             "n_train": len(tr), "n_test": len(te), "n_features": len(style_cols),
             "n_categories": len(cat_cols), "seed": seed}
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=2)
    with open(os.path.join(a.out, "stats.tex"), "w") as f:
        for k, mac in [("n_raw", "nraw"), ("n_clean", "nclean"), ("n_train", "ntrain"),
                       ("n_test", "ntest"), ("n_cg", "ncg"), ("n_or", "nor"),
                       ("n_features", "nfeat"), ("n_conflicting_texts", "nconf")]:
            f.write(f"\\renewcommand{{\\{mac}}}{{{stats[k]:,}}}\n")
        f.write(f"\\renewcommand{{\\nremoved}}{{{n_raw - n_clean:,}}}\n")

    # ---------- main comparison M0-M4 ----------
    names = {"M0": "TF-IDF + LR (M0)", "M1": "Stylometric + LR (M1)",
             "M2": "Stylometric + RF (M2)", "M3": "Stylometric + HGB (M3)",
             "M4": "Hybrid LR (M4)"}
    rows, probs = [], {}
    for m in names:
        p = fit_predict(m, tr, te, X, y, texts, style_cols, seed)
        probs[m] = p
        rows.append({"model": names[m], **metrics(y[te], p)})
        print(m, rows[-1])
    main_df = pd.DataFrame(rows)
    main_df.to_csv(os.path.join(a.out, "metrics_main.csv"), index=False)
    with open(os.path.join(a.out, "table_perf.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
                "\\textbf{Model} & \\textbf{Acc. (\\%)} & \\textbf{Prec.} & \\textbf{Rec.} & "
                "\\textbf{F1} & \\textbf{AUC}\\\\\n\\midrule\n")
        for r in rows:
            f.write(f"{r['model']} & {f2(r['acc'],2)} & {f2(r['prec'])} & {f2(r['rec'])} & "
                    f"{f2(r['f1'])} & {f2(r['auc'])}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---------- robustness: repeated stratified splits (mean +/- s.d.) ----------
    rep_rows = []
    for k in range(a.repeats):
        sd = seed + k
        tr_k, te_k = train_test_split(idx, test_size=a.test_size, stratify=y, random_state=sd)
        for m in names:
            p = fit_predict(m, tr_k, te_k, X, y, texts, style_cols, sd)
            rep_rows.append({"seed": sd, "model": names[m], **metrics(y[te_k], p)})
        print("repeat seed", sd, "done")
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(os.path.join(a.out, "repeated_splits.csv"), index=False)
    with open(os.path.join(a.out, "table_repeat.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lcc@{}}\n\\toprule\n"
                "\\textbf{Model} & \\textbf{Acc. (\\%)} & \\textbf{AUC}\\\\\n\\midrule\n")
        for m in names.values():
            g = rep[rep.model == m]
            f.write(f"{m} & {g.acc.mean():.2f} $\\pm$ {g.acc.std(ddof=1):.2f} & "
                    f"{g.auc.mean():.3f} $\\pm$ {g.auc.std(ddof=1):.3f}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    with open(os.path.join(a.out, "stats.tex"), "a") as f:
        f.write(f"\\renewcommand{{\\nrepeats}}{{{a.repeats}}}\n")

    # ROC figure
    plt.figure(figsize=(3.4, 3.0))
    for m in names:
        fpr, tpr, _ = roc_curve(y[te], probs[m])
        plt.plot(fpr, tpr, label=m)
    plt.plot([0, 1], [0, 1], "k:", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "fig_roc.pdf")); plt.close()

    # ---------- permutation importance (M3, test set, drop in ROC-AUC) ----------
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=seed)
    gb.fit(X.iloc[tr][style_cols], y[tr])
    pi = permutation_importance(gb, X.iloc[te][style_cols], y[te], scoring="roc_auc",
                                n_repeats=5, random_state=seed, n_jobs=-1)
    imp = pd.DataFrame({"feature": style_cols, "auc_drop": pi.importances_mean,
                        "sd": pi.importances_std}).sort_values("auc_drop", ascending=False)
    imp.to_csv(os.path.join(a.out, "permutation_importance.csv"), index=False)
    top = imp.head(12)[::-1]
    plt.figure(figsize=(3.4, 3.0))
    plt.barh(top["feature"], top["auc_drop"], xerr=top["sd"])
    plt.xlabel("Drop in ROC-AUC"); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "fig_importance.pdf")); plt.close()

    # ---------- leave-one-group-out ablation (M3, same split) ----------
    full = metrics(y[te], probs["M3"])
    abl = [{"group": "None (all features)", "auc": full["auc"], "f1": full["f1"],
            "d_auc": 0.0}]
    for g, cols in group_cols.items():
        keep = [c for c in style_cols if c not in cols]
        p = fit_predict("M3", tr, te, X, y, texts, keep, seed)
        mm = metrics(y[te], p)
        abl.append({"group": g, "auc": mm["auc"], "f1": mm["f1"], "d_auc": mm["auc"] - full["auc"]})
    pd.DataFrame(abl).to_csv(os.path.join(a.out, "ablation.csv"), index=False)
    with open(os.path.join(a.out, "table_ablation.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
                "\\textbf{Ablated feature group} & \\textbf{AUC} & \\textbf{F1} & "
                "\\boldmath$\\Delta$\\textbf{AUC}\\\\\n\\midrule\n")
        for r in abl:
            f.write(f"{r['group']} & {f2(r['auc'])} & {f2(r['f1'])} & {r['d_auc']:+.3f}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---------- leave-one-category-out transfer (M0, M3, M4) ----------
    # Category dummies are excluded here: the held-out category is unseen in training.
    nocat = num_cols
    cats = df["category"].values
    cc = []
    for c in sorted(set(cats)):
        te_c = np.where(cats == c)[0]
        tr_c = np.where(cats != c)[0]
        if len(set(y[te_c])) < 2 or len(te_c) < 50:
            continue
        row = {"category": c, "n": len(te_c)}
        for m in ("M0", "M3", "M4"):
            p = fit_predict(m, tr_c, te_c, X, y, texts, nocat, seed)
            mm = metrics(y[te_c], p)
            row[f"{m}_auc"], row[f"{m}_f1"] = mm["auc"], mm["f1"]
        cc.append(row)
        print("LOCO", row)
    ccd = pd.DataFrame(cc)
    ccd.to_csv(os.path.join(a.out, "cross_category.csv"), index=False)
    with open(os.path.join(a.out, "table_crosscat.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}p{2.6cm}rcccccc@{}}\n\\toprule\n"
                "\\textbf{Held-out category} & $n$ & \\multicolumn{2}{c}{\\textbf{M0}} & "
                "\\multicolumn{2}{c}{\\textbf{M3}} & \\multicolumn{2}{c}{\\textbf{M4}}\\\\\n"
                " & & AUC & F1 & AUC & F1 & AUC & F1\\\\\n\\midrule\n")
        for r in cc:
            name = re.sub(r"_5$", "", str(r["category"])).replace("_", " ").replace("&", "\\&")
            f.write(f"{name} & {r['n']:,} & {f2(r['M0_auc'])} & {f2(r['M0_f1'])} & "
                    f"{f2(r['M3_auc'])} & {f2(r['M3_f1'])} & {f2(r['M4_auc'])} & "
                    f"{f2(r['M4_f1'])}\\\\\n")
        if len(ccd):
            f.write("\\midrule\n")
            f.write("Mean & & " + " & ".join(
                f2(ccd[k].mean()) for k in ["M0_auc", "M0_f1", "M3_auc", "M3_f1",
                                            "M4_auc", "M4_f1"]) + "\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print("Done. Outputs in", a.out)


if __name__ == "__main__":
    main()
