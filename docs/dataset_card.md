# Dataset card

The primary dataset is the Mexwell copy of Salminen et al., *Creating and detecting fake reviews of online products*, Journal of Retailing and Consumer Services 64, 102771. The original reviews come from Amazon categories. The generated class is GPT-2 output. OR maps to 0 and CG to 1. Labels describe the benchmark classes and carry no independent verification of fraud or review honesty.

The supplied copy contains 40,432 rows and exactly 20 same-label duplicate removals. The resulting 40,412 rows include 20,215 OR and 20,197 CG across ten categories. The cleaning manifest records the byte hash, per-category counts and indexed removals. Stable IDs are zero-based raw CSV row positions. The stricter schema checks reproduce the same membership as the supplied legacy script on this input.

The release includes split IDs and scores without raw or cleaned review text. Obtain the dataset from the supplied archive or [Kaggle](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset). Consult the upstream terms before redistribution. The [paper](https://doi.org/10.1016/j.jretconser.2021.102771) and [authors’ research repository](https://github.com/joolsa/FakeReviews) document its provenance.

The [Flowerly DeepSeek dataset card](https://huggingface.co/datasets/Flowerly/modern-fake-reviews) declares CC BY 4.0 and describes a shared Salminen source pool. The [publisher’s provenance](https://github.com/PurplexyFlower/Fake-review/blob/a1a77c419a59658f6cf06ea5c27e4f0bdab25229/DATA_PROVENANCE.md) documents raw generated CSV fields, including `src_idx`, and caveats about the provider alias. The paired transfer uses the raw generations and their matching indexed source rows. See the overlap report for exclusion counts. No external input bytes are included.

MAGE covers broader domains, and the [Zenodo candidate](https://zenodo.org/records/18162470) has restricted service and business review files. Neither was used to test the product-review detector. The other candidate GitHub repository could not be verified from the reference URL.


## GitHub distribution

Redistribution clearance for the complete Salminen/Kaggle review corpus was not established. The Flowerly dataset card declares CC BY 4.0 and the publisher identifies upstream Amazon-derived material. The Git repository carries links and research outputs consisting of counts, row and group IDs, labels, categories, metrics and model scores. It excludes source review text and dataset copies. Obtain the inputs using the links above and keep local data in the ignored `data/` directory.
