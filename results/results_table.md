# Results

Measured on 2026-11-28 22:17:58. The test set was read once, by `scripts/08_evaluate.py`.

## Headline: random held-out set, n = 20000

| Model | Pearson r2 | Spearman rho |
|---|---|---|
| Interpretable baseline (ridge, 38 features) | 0.700 | 0.814 |
| This project's CNN (mean of 3 seeds, sd 0.0004) | 0.926 | 0.946 |
| Published reference (Sample et al. 2019) | 0.934 | - |

Pass mark set in advance: Pearson r2 >= 0.90. Verdict: **reproduced**.

For scale, the paper's own position-specific k-mer linear model reaches 0.66 on its test set.

## Every evaluation set

| Evaluation set | n | Baseline r2 | CNN r2 (mean) | CNN r2 (sd) | CNN Spearman |
|---|---|---|---|---|---|
| Random held-out, top 20,000 by reads (primary) | 20000 | 0.700 | 0.926 | 0.0004 | 0.946 |
| Random low-read tail, 46,033 rows (never trained on) | 46033 | 0.234 | 0.318 | 0.0009 | 0.601 |
| Natural human + SNV, top 25,000 by reads | 25000 | 0.596 | 0.785 | 0.0041 | 0.874 |
| Natural human + SNV, all rows | 50600 | 0.565 | 0.726 | 0.0041 | 0.837 |
| Variable-length human UTRs, last 50 nt | 11208 | 0.267 | 0.303 | 0.0054 | 0.546 |
|     of length 50-59 nt | 2209 | 0.427 | 0.520 | 0.0055 | 0.721 |
|     of length 60-74 nt | 3415 | 0.331 | 0.385 | 0.0059 | 0.614 |
|     of length 75-100 nt | 5584 | 0.208 | 0.227 | 0.0052 | 0.457 |

The paper reports 0.811 on the natural top-25,000 set, with a model that was additionally retrained on homopolymer-rich designed sequences; this project does not retrain, so the two natural-set numbers are not like for like.

## Variant effect: log2 change in MRL between a variant and its wild type

Pairs are joined on the wild-type sequence (`mother`); see addendum 1 of the README. 2014 pairs here against the 1597 the paper reports -- the paper does not describe its pairing in detail, so this is an uncertainty rather than a disagreement.

| Subset | n | Baseline r2 | CNN r2 (mean) | Paper |
|---|---|---|---|---|
| All pairs | 2014 | 0.339 | 0.494 | 0.555 |
| Single-nucleotide changes only | 1941 | 0.319 | 0.474 | - |
| Absolute log2 change above 0.5 | 63 | 0.607 | 0.716 | 0.760 |

## Per seed, primary set

| Seed | Pearson r2 | Spearman rho |
|---|---|---|
| 1337 | 0.927 | 0.947 |
| 1338 | 0.926 | 0.946 |
| 1339 | 0.926 | 0.947 |

Learning rate 0.001, chosen on validation from two candidates; ridge alpha 10, chosen by cross-validation on the training set.
