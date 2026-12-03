# VERITY · Review Intelligence & Moderation

VERITY (GIM project 19A-V2) compares lexical and stylometric models for detecting generated English product reviews. It includes five reproduced benchmark classifiers, enhanced feature and fusion experiments, paired uncertainty, grouped and category holdouts, and a local Streamlit app for human review triage. The benchmark labels refer to review authorship and carry no independent fraud determination.

## Run the app

Use Python 3.13.9 for the tested Windows configuration. From this directory, create a virtual environment and install the lock.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r environment-lock.txt
```

On Linux or macOS, use `python3 -m venv .venv` and substitute `.venv/bin/python` for the Windows executable. `requirements.txt` pins the direct dependencies and `environment-lock.txt` records the complete Windows-tested environment. Other OS and Python builds can affect numerical tolerances and package availability. The Git repository ships the model manifests and measured results. To enable predictions after a fresh clone, obtain the benchmark CSV using the source below, then generate the local model files and start the app. If you already have the trusted model files from your local VERITY release, you can copy them into `artifacts/` alongside their matching manifests. The dashboard checks the artifact digest and tested scikit-learn version.

```powershell
.\.venv\Scripts\python.exe run.py train --data "data/raw/fake reviews dataset.csv"
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

## Reproduce the study

Extract `fake reviews dataset.csv` from the supplied ML project archive or download the [Kaggle dataset](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset). Place it in `data/raw/`, or pass another path. Confirm the hash and counts against `results/dataset_manifest.json`.

```bash
python run.py prepare-data
python run.py train
python run.py evaluate
python -m pytest -q
```

`prepare-data` writes the cleaned CSV locally. `train` fits models and writes scores, splits and experiment tables. `evaluate` regenerates figures and LaTeX from saved predictions without fitting. The combined command is `python run.py all`. Use `--out` and `--artifacts` for isolated runs, `--smoke` for a stratified 1,500-review run in separate subdirectories, or `--core-only` for the five benchmark models, grouping, paired statistics and moderation. The original-style CLI still works with `python fake_review_pipeline.py --data "data/fake reviews dataset.csv" --out results`. The original submitted source remains available as `src/original.py`.

### Related-source DeepSeek transfer

Download the publisher’s [raw generated CSV](https://raw.githubusercontent.com/PurplexyFlower/Fake-review/a1a77c419a59658f6cf06ea5c27e4f0bdab25229/dataset/sota_fakes_deepseek.csv) and [indexed human source CSV](https://raw.githubusercontent.com/PurplexyFlower/Fake-review/a1a77c419a59658f6cf06ea5c27e4f0bdab25229/dataset/fake%20reviews%20dataset.csv) from the recorded commit. Keep them in a private local data directory. The supplied primary copy matched the publisher’s source bytes in this run. The retrieved generated CSV byte hash is recorded in the overlap report. It differs from the digest written in the publisher’s provenance document, so use the observed commit, hash and source-ID checks to identify this exact evaluation.

```bash
python run.py evaluate-external --external data/sota_fakes_deepseek.csv --external-source "data/fake reviews dataset.csv"
python run.py evaluate
```

The runner validates source row ID bounds, category, stars and labels. It excludes matching normalized training text and original-source clusters touching benchmark training. The provider alias is recorded in the raw file. The experiment uses the same source pool and supports only related-source transfer claims. See the [dataset card](docs/dataset_card.md) and [overlap report](results/external_overlap_report.json).

## Measured results

The run retained 40,412 reviews after cleaning and evaluated 8,083 on the seed-42 benchmark holdout.

| Model | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| M0 | 94.20% | 0.9413 | 0.9848 |
| M1 | 81.76% | 0.8163 | 0.9037 |
| M2 | 85.91% | 0.8594 | 0.9389 |
| M3 | 87.29% | 0.8726 | 0.9493 |
| M4 | 94.98% | 0.9497 | 0.9883 |
| M6 | 95.71% | 0.9568 | 0.9916 |
| M7 | 95.78% | 0.9576 | 0.9925 |

M4 improved on M0 by 0.78 percentage points on the random split and 0.67 points on the grouped split. M4 flagged 0.74% of the generated reviews in the 4,043-pair related-source DeepSeek transfer at a cutoff of 0.5. M7 flagged 0.67%. A high benchmark score therefore provides weak evidence of transfer to this newer generator. See the [report revision notes](docs/report_revision_notes.md) for effect sizes, confidence intervals and context experiments.

## Repository contents

| Path | Contents |
|---|---|
| `run.py`, `fake_review_pipeline.py` | CLI and compatibility entry point |
| `src/` | Cleaning, grouping, feature extraction, models, statistics, moderation and figure generation |
| `app/`, `.streamlit/` | Six dashboard pages and palette |
| `results/` | Measured tables, split and prediction IDs, manifests, figures and LaTeX |
| `artifacts/` | Published-run model manifests and checksums. Training creates ignored local binaries |
| `resources/` | Feature dictionary and linguistic lists |
| `docs/`, `tests/` | Academic documentation and verification |

Use the [methodology](docs/methodology.md), [model card](docs/model_card.md), [faculty feedback matrix](docs/faculty_feedback_matrix.md) and [AI assistance log](docs/ai_assistance_log.md) for academic review. See the [release checklist](docs/release_checklist.md) for GitHub publication. Code rights and the team’s public license choice are pending. Raw review text, dataset copies, serialized models and the original academic documents are excluded from the Git repository. Reproducibility tables contain benchmark row IDs, labels, categories, grouping metadata and model scores where applicable.

If the app reports missing models, run `python run.py train` with the exact environment. If a dataset is missing, check its filename, CSV headers and path. For an occupied Streamlit port, add `--server.port 8765`. For slow hardware, begin with the smoke run and keep its results out of the academic tables.

