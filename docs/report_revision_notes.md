# Report revision notes

These notes provide the student team with measured facts and source files for its own manuscript revisions.

## Benchmark table and method

The supplied script rerun produced M0 94.20%, M1 81.76%, M2 85.91%, M3 87.29% and M4 95.00%. The release runner, whose shared vocabulary and fold-fitted category handling differ from the inherited runner, produced M0 94.20%, M1 81.76%, M2 85.91%, M3 87.29% and M4 94.98%. M4 differs by two classifications on the 8,083-review holdout between the executions. The supplied script rerun and release runner agree on M3, which is 0.36 percentage points below the reported 87.65%. The earlier environment is documented in the archive, and library differences are a possible source of the M3 discrepancy. No causal attribution was independently isolated.

Use `results/model_metrics.csv` and `results/latex/table_perf.tex` for the release table. `results/legacy_rerun_metrics.csv` gives the independent rerun of the supplied script. Use `results/repeated_split_results.csv` as descriptive repeated-split evidence, `results/ablation_results.csv` for the feature-group reruns and `results/category_transfer.csv` for the ten category experiments. Figures can be regenerated with `python run.py evaluate`. The updated permutation importance ranks character count first, with mean AUC drop 0.118.

## Paired uncertainty and related text

The random holdout M4 minus M0 effects were +0.7794 percentage points accuracy, +0.00839 F1 and +0.00350 ROC-AUC. The corresponding 95% cluster-bootstrap intervals were [0.3216, 1.2492] points, [0.00369, 0.01309] and [0.00196, 0.00509]. Paired correctness was 7,459 both correct, 251 both wrong, 155 M0 only and 218 M4 only. Nominal exact McNemar p = 0.00130. Related-text dependence motivates prioritising the cluster intervals over that p-value.

The group audit found 98 non-singleton clusters encompassing 223 reviews. There were 47 detected related-text edges crossing the random split and zero crossing the grouped split. The grouped M4 ROC-AUC was 0.9846 and M0 was 0.9819. The grouped accuracy gain was +0.6688 percentage points with 95% cluster interval [0.1860, 1.1500]. These are comparisons across different holdout memberships. The differences do not isolate leakage as the sole cause of the performance change. See `bootstrap_results.csv`, `statistical_tests.json` and `group_summary.json`.

## Originality experiments

On the exact length-matched 6,226-review subset, F0–F3 ROC-AUCs were 0.9376, 0.9570, 0.9545 and 0.9568. Adding profile deviations raised AUC compared with F2 and achieved essentially the same AUC as F1. F3 had 88.85% accuracy versus F1's 88.34% on this subset. On the full test, F1 had the strongest style-only ROC-AUC (0.9621). Context features supported a small F2-to-F3 improvement, with no demonstrated external improvement. M7 selected F1 and 5% style weight on the policy partition. M7 achieved 95.78% accuracy and 0.9925 ROC-AUC, versus M6’s 95.71% and 0.9916. The live app uses a different text-only policy with a zero fusion weight on the style branch, while still displaying its score and using disagreement in abstention.

The frozen app policy covered 82.58% of benchmark observations with 2.32% error among covered reviews. Its full-coverage error was 6.15%. These figures come from `uncertainty_results.csv` and apply to benchmark conditions.

## Modern generator and workload

Source matching identified 16,173 external originals whose normalized text appeared in benchmark training. The final related-source transfer cohort comprised 4,043 source pairs. M4 detected 0.74% of the generated pairs’ DeepSeek reviews at threshold 0.5 and its ROC-AUC was 0.4209. The M7 equivalents were 0.67% and 0.3641. Report the measured failure to transfer in this cohort and the dependence on shared source data. The transfer excludes detected overlaps but has no approximate scan of external generated text against all primary examples and no GPT-2 source-family IDs.

At an assumed volume of 10,000 reviews per day, generated prevalence of 5%, and capacity of 500 inspections at two minutes each, the held-out M4 ranking projects about 413 detected generated reviews, 87 false alerts and 87 missed. Random inspection of 500 projects 25 detected, 475 false alerts and 475 missed under the same assumptions. Both require 16.7 hours. This is a reweighted benchmark scenario. It does not establish performance on a live platform or on the DeepSeek cohort.

The GitHub URL and signed-out access require the author team's publication step. The team must also complete its actual academic AI-use verification and record the result.

