# Experiment log

- Read the 19A-V2 report, feedback and original pipeline. Independently reran the supplied source with the supplied CSV.
- Trained the five release models and fitted a separate, calibrated inference policy. Saved exact, random, grouped and policy split memberships.
- Ran 10,000 paired bootstrap resamples per reported configuration, related-text grouped holdout, repeated splits, ten category holdouts, feature ablation and permutation importance.
- Ran enhanced F0–F3 benchmarks, text-only and metadata-assisted F1, sparse lexical M6, and M7. Evaluated the related-source DeepSeek cohort with frozen artifacts.
- Installed the pinned stack in a clean Windows virtual environment and checked package consistency. Used application tests and a live browser to score a sample, upload and score a CSV, download batch results, and verify the moderation projection.
- Diagnosed a figure-render error caused by CSV import treating the ablation label None as missing. Corrected label handling and rerendered from existing predictions.

## Remaining scope

A genuinely independent modern product-review dataset, true GPT-2 family identifiers, approximate cross-dataset matching of generated text, additional paired confidence intervals on M6–M7, and a sensitivity study over alternative group thresholds remain open. The enhanced context variants were cross-fitted on the random development split. The grouped experiment covers M0, M3 and M4. The app uses linear branch attribution and has no optional batch similarity or SHAP view. Full results were executed on a Windows CPU environment. Linux and macOS execution were not independently checked.

