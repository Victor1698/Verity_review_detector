# Model card

VERITY supports local human triage of English product reviews. Its generated-text score measures resemblance to the development benchmark. The classifier should not be used for automated removal, proof of deception or decisions about reviewers.

The benchmark bundle contains five models trained on the original random split. The live app uses a calibrated text-only logistic-regression policy with a stylometry branch and a word-TF-IDF branch. The branch weights and abstention rules are selected on a policy partition disjoint from model fitting and sigmoid calibration. This gives a usable path when category and rating are missing. Supplied metadata can refine the displayed original-review reference profile. Scores reflect the training domain and its prior.

See the model manifest for dataset and artifact hashes and partition sizes. See `results/model_metrics.csv`, `results/calibration_results.csv`, `results/uncertainty_results.csv` and `results/generator_transfer.csv` for measurements. The default planner uses held-out M4 rankings as the explicitly named reference. The app’s text-only deployment score uses separate validation and calibration samples.

Important failure modes include reviews with fewer than five word tokens, unfamiliar languages and domains, highly templated original reviews, score shifts from newer generators, and training-dependent stylistic cues. Related-text grouping is approximate. The modern transfer cohort shares the upstream source pool, and the release has no independent platform or generator validation.

