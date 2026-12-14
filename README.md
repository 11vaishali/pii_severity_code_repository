# Record-level PII severity classification on PII43k

Code and results accompanying the authors' manuscript on record-level PII severity classification with a proposed AWS Macie integration (Gupta, Kolhe, Pallavi, Chauhan; Manipal University Jaipur).

The study assigns each record of the synthetic PII43k corpus to one of four severity tiers (None, Low, Medium, High) and compares a majority-class predictor, a local regex baseline, a URA-only decision tree, logistic regression and two Random Forests (TF-IDF, and TF-IDF + URA). Amazon Macie is part of the proposed architecture only; it is **not** executed by this code.

## Data

The dataset is **not** included, because its licence does not allow redistribution. Obtain PII43k from the Ai4Privacy `pii-masking-65k` repository on Hugging Face (https://huggingface.co/datasets/ai4privacy/pii-masking-65k, DOI 10.57967/hf/2012), subject to the Ai4Privacy licence.

The CSV used in the paper has columns `Template`, `Filled Template`, `Tokenised Filled Template`, `Tokens` and SHA-256 digest:

```
f2dfae764bf6e8c7d2d65e7202b80c2e8a8c2dc2f4ab010f1302190de15c7eb0
```

Only `Filled Template` is used as model input. `Tokens` (BIO labels) is used only to build the ground truth, and `Template` only for the template-overlap check.

## Run

```
pip install -r requirements.txt
python run.py PII43k.csv      # about 11 minutes on 2 CPU cores
python stats.py               # significance tests reported in Section 6
```

All outputs are written to `results/`. The files in `results/` in this repository are the exact outputs reported in the paper.

## Outputs (`results/`)

| File | Contents |
|---|---|
| `audit.json` | Validation audit: excluded rows, class counts, template-cluster statistics, URA range |
| `mapping.json` | Category-to-severity mapping (paper Table 2) |
| `metrics.csv` | Accuracy and macro P/R/F1 per model; splits `holdout`, `cv1`–`cv5` (stratified), `gcv1`–`gcv5` (template-grouped) |
| `per_class.csv` | Hold-out per-class precision, recall and F1 (paper Table 7) |
| `matrices.json` | Hold-out confusion matrices (paper Table 6) |
| `predictions.csv` | Hold-out prediction of every model for every record |
| `category_subgroups.csv` | Category-conditioned accuracy and flag rates (paper Table 9) |
| `scores.csv`, `score_audit.json` | Exploratory weighted score per record and its summary (Section 7.2) |
| `rf_importance.csv`, `lr_coefficients.csv` | Random Forest feature importances (Table 11) and logistic-regression coefficients |
| `stats_output.txt` | Output of `stats.py` |

When reading `predictions.csv` or `per_class.csv` with pandas, pass `keep_default_na=False`; otherwise the tier label `None` is read as a missing value.

## Settings

- TF-IDF: up to 6,000 unigram and bigram features, minimum document frequency 2, sublinear TF, fitted on training folds only.
- Random Forests: 200 trees, unlimited depth, minimum leaf size 1, `class_weight="balanced_subsample"`, seed 42.
- Logistic regression: L2, C = 1, balanced class weights, lbfgs, 500 iterations.
- Splits: stratified 80/20 hold-out (seed 42); five-fold stratified CV on the 80% working set; five-fold stratified group CV with MinHash clusters (word 3-shingles, 128 permutations, Jaccard ≥ 0.7).

## Licence

Code: MIT (see `LICENSE`). Dataset: see the Ai4Privacy licence.
