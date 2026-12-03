# Faculty feedback completion matrix

| Criterion | Prior mark | Evidence in this release | Status |
|---|---:|---|---|
| Relevance | 3.2/4 | `docs/model_card.md`, analysis and moderation pages | Implemented, academic scope retained |
| Significance | 2.9/4 | `moderation_results.csv`, `generator_transfer.csv`, planner, capacity tests | Workload tested. Related-source generator transfer has limited scope |
| Originality | 4.1/6 | `length_control_results.csv`, `context_feature_results.csv`, `uncertainty_results.csv`, `ablation_results.csv` | Empirical comparisons executed when their result files are present |
| Achievement | 3.4/4 | `model_metrics.csv`, paired predictions, `bootstrap_results.csv`, `statistical_tests.json` | Five models trained and paired results measured |
| Writing | 3.4/4 | `docs/report_revision_notes.md` and `docs/ai_assistance_log.md` | Author revision and course verification pending |
| Reproducibility | 1.2/4 | README, environment lock, split files, manifests, tests, execution commands | Local release prepared. Public URL and signed-out verification pending |
| Technical quality | 3.1/4 | `group_summary.json`, `group_split.csv`, `grouped_evaluation.csv`, `external_overlap_report.json` | Training isolation and approximate group holdout tested. Source-pool independence remains unavailable |

Priority action one requires the authors to publish, verify anonymous access and record the actual AI declaration. Priority action two is addressed by paired review- and cluster-level intervals, McNemar counts, split membership and group audits. Priority action three is addressed by the measured moderation scenario and a shared-source modern generator experiment, subject to the dataset-card limitations.

