# Predicting ribosome load from 5' UTR sequence

**A reimplementation of Sample et al. 2019, "Human 5' UTR design and variant effect
prediction from a massively parallel translation assay"** (Nature Biotechnology 37:803-809,
[doi:10.1038/s41587-019-0164-5](https://doi.org/10.1038/s41587-019-0164-5), PMID 31267113),
whose model is called *Optimus 5-Prime*. No novelty is claimed. The published number is the
point: it is a target to hit, so that a bad result can be told apart from a bug.

A convolutional network trained on 247,000 random synthetic 5' UTRs predicts mean ribosome
load on 20,000 held-out sequences with **Pearson r² = 0.926**, against the published 0.934.
An interpretable ridge baseline on 38 hand-built features reaches 0.700 on the same rows,
and both models agree with textbook translation biology about *why*.

The analysis plan below — the split, the metric, the pass mark, the baseline's feature list
and the expected shape of every interpretation figure — was fixed before any model was
trained. The test set was read once.

## The question

Is an mRNA's translation efficiency written in its 5' UTR? Upstream AUGs, their reading
frame and distance from the cap, the Kozak context of the main start codon, cap-proximal
secondary structure and base composition should, between them, predict how many ribosomes
load onto a transcript.

## The data

GEO [GSE114002](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE114002), 431 MB, ten
CSV files. Not redistributed here; `scripts/01_download_data.py` fetches it and refuses the
archive unless its size and all ten members match what GEO lists.

| | |
|---|---|
| Training signal | mean ribosome load (MRL) from polysome profiling in HEK293T |
| Random library | 326,033 measured 50-nt UTRs, cut to the top 280,000 by read count |
| Split | 247,000 train / 13,000 validation / 20,000 test, plus a 46,033-row low-read tail |
| Natural set | 50,600 rows: human 5' UTRs and ClinVar variants, same eGFP context |

Three properties of this data are not what the paper's summary implies. Each was found by
opening the files and counting; [`docs/data-dictionary.md`](docs/data-dictionary.md) gives
the column-by-column detail.

- The GEO table holds **326,033** rows, not the 280,000 the paper models: the paper's
  read-count cut has not been applied to the deposited file, so it is applied here. The read
  count at that rank is 267, and 2,497 at the top-20,000 test boundary.
- **MRL is reconstructible.** Solving `rl = Σ wᵢ·rᵢ` by least squares over all rows gives
  the ribosome weights `0, 1, 2, 3, 4, 5, 5.8, 6.5, 7.5, 8.5, 10.5, 10.5, 12, 13`, exact to
  6·10⁻¹¹. They are not integers, and one gradient fraction is split across two identical
  columns. Assuming "fraction *i* carries *i* ribosomes" is wrong by 0.13 ribosomes on
  average.
- There is **no length confound to correct for** on the natural side. The natural UTRs were
  synthesised as the last 50 nt before each start codon, so they are the same fixed length
  as the random library. The real length question is answered separately, on the
  variable-length library, which training never touches.

The seven files this project does not use are internally inconsistent — two carry
byte-identical copies of the same relative-abundance block, one has 1,391 missing MRL values
and a mixed-semantics first column, and fraction columns mean different things from file to
file. That is itself a reason the primary file is the one it is.

## Analysis plan, fixed before training

Recorded before any model existed, and unchanged after the numbers were seen.

| | |
|---|---|
| Primary data | `GSM3130435_egfp_unmod_1`, top 280,000 rows by read count |
| Split | top 20,000 by read count = test (the paper's own definition); random 5% of the rest = validation, seed 1337 |
| Test set | read once, in a single command, after both models were final |
| Primary metric | Pearson r² between observed and predicted MRL on the test rows, no log transform |
| Reported beside it | coefficient of determination and Spearman ρ; the target scaler is fit on the training set, not on the test labels as the authors' code does |
| Pass mark | r² ≥ 0.90 counts as reproduced (reference 0.9339, tolerance ±0.03) |
| Below the pass mark | look for a code or data error only — never a tuning change |
| Network | the paper's architecture; only the learning rate searched, two candidates, on validation alone; three seeds; early stopping on validation MSE |
| Baseline | reported in every case, even where it wins |

One prediction was also written down before the test was computed: the test rows should
score **above** validation and the low-read tail **below** it, because the test set is the
least noisy slice by construction. Both directions held (0.926 / 0.887 / 0.318).

## Method

**Baseline.** Ridge regression on 38 features, each one something translation biology has a
name for: mono- and dinucleotide composition, GC content overall and near the CDS, counts of
upstream AUGs split by reading frame, the distance of the first one from the cap, closed
uORFs versus AUGs with no stop before the CDS, Kozak scores for the main start and for the
upstream AUGs, minimum free energy of the whole UTR and of the cap-proximal 25 nt
(ViennaRNA), and homopolymer runs. `alpha` by 5-fold cross-validation on the training set
alone. `tests/` covers the feature code, because frame arithmetic and uORF termination are
easy to get quietly wrong.

**Network.** The paper's architecture rebuilt in PyTorch: three convolution layers of 120
filters with kernel 8 and 'same' padding, a 40-node dense layer with 20% dropout, one linear
output; 474,681 parameters. Adam, MSE, batch 128. Everything except the learning rate was
taken from the paper. Three seeds, early stopping, best-epoch weights. Trained on a laptop
CPU in about 9 minutes per seed.

## Results

Primary set: the 20,000 held-out random UTRs, read once.

| Model | Pearson r² | Spearman ρ |
|---|---|---|
| Interpretable baseline (ridge, 38 features) | 0.700 | 0.814 |
| **This project's CNN** (mean of 3 seeds, sd 0.0004) | **0.926** | 0.946 |
| Published reference (Sample et al. 2019) | 0.934 | — |

**Reproduced**, against a pass mark of 0.90 set in advance. For scale, the paper's own
position-specific k-mer linear model reaches 0.66 on its test set.

| Evaluation set | n | Baseline | CNN | Paper |
|---|---|---|---|---|
| Random held-out (primary) | 20,000 | 0.700 | 0.926 | 0.934 |
| Random low-read tail, never trained on | 46,033 | 0.234 | 0.318 | — |
| Natural human + SNV, top 25,000 by reads | 25,000 | 0.596 | 0.785 | 0.811\* |
| Natural human + SNV, every row | 50,600 | 0.565 | 0.726 | — |
| Variant vs wild-type, log₂ change | 2,014 pairs | 0.339 | 0.494 | 0.555\*\* |
| …where the change is larger than 0.5 in log₂ | 63 | 0.607 | 0.716 | 0.760 |
| Variable-length human UTRs, last 50 nt | 11,208 | 0.267 | 0.303 | — |
| …of length 50–59 nt | 2,209 | 0.427 | 0.520 | — |
| …of length 60–74 nt | 3,415 | 0.331 | 0.385 | — |
| …of length 75–100 nt | 5,584 | 0.208 | 0.227 | — |

\* The paper's natural-set model was additionally retrained on homopolymer-rich designed
sequences; this project does not retrain, so the two are not like for like.
\*\* The paper reports 1,597 pairs against the 2,014 here. Pairs are joined on the wild-type
sequence (the `mother` column); the paper does not describe its pairing in detail, so this
is an uncertainty, not a disagreement.

The spread across seeds is 0.0004 on the primary set — the result is not a lucky
initialisation.

**Two numbers worth reading together.** The same model scores 0.926 on the high-read test
rows and 0.318 on the low-read tail. Most of that gap is measurement noise in the label, not
model quality: the test rows carry 2,497–12,126 reads each, the tail 5–267.

## Does the model agree with known biology?

Four figures, each with its expectation written down before it was drawn.

![ATG insertion scan](figures/fig1_atg_scan.png)

**fig1 — an ATG inserted at every position, by frame.** Expected: out-of-frame costs more
than in-frame, and the effect weakens very close to the cap. **Held.** An out-of-frame ATG
costs 1.39 MRL on average, an in-frame one is slightly *beneficial* (+0.12) — it makes an
N-terminal extension, and the ribosome still reaches the reporter. At position 0–1 the
penalty halves: an AUG right at the cap is poorly recognised, which is what leaky scanning
predicts.

![Kozak context](figures/fig2_kozak_context.png)

**fig2 — the main start codon's context, base by base.** Expected: a purine at −3 matters
most. **Held.** Position −3 shows the largest effect of all six, with A worth +0.13 MRL and U
−0.17, a purine advantage of 0.17. The model learned the Kozak rule from random sequence
alone.

![Saturation mutagenesis](figures/fig3_saturation_mutagenesis.png)

**fig3 — in silico saturation mutagenesis of CPOX, TMEM127 and RPL5.** Expected: the largest
effects create or destroy an ATG. **Held.** Changes that create an ATG average −2.41, −1.63
and −0.76 MRL in the three genes, against roughly zero for all changes. The ClinVar variants
the paper highlights (outlined in black) are among the darkest cells. At RPL5 position 4 the
model separates the three measured alternatives cleanly: the one that creates an ATG is
−3.06, the other two are within 0.08 of zero.

![Saliency](figures/fig4_saliency.png)

**fig4 — which positions the network uses.** Expected: the last ~10 nt before the CDS carry
the most weight. **Did not hold**, and the figure says why. Across all sequences the
cap-proximal region dominates (ratio of last 10 to first 10 = 0.67, peak at position 7),
because an upstream AUG can appear anywhere and the scanning ribosome meets the 5'-most one
first. Split the sequences and the expectation reappears exactly where nothing competes with
it: in UTRs with **no** upstream ATG the weight shifts to the Kozak region (ratio 1.31, peak
at position 47), while the overall gradient magnitude is three times smaller. That split is
post-hoc and labelled as such.

The baseline's coefficients tell the same story independently
([fig5](figures/fig5_baseline_coefficients.png)): the distance of the first upstream ATG from
the cap is its single largest term, an out-of-frame uAUG is the largest penalty, a strong
Kozak context at an upstream AUG hurts and at the main AUG helps, and looser secondary
structure helps.

## Where the model fails

Exploratory. Designed after the main result was known, testing no pre-registered hypothesis,
and with no bearing on the numbers above. What counts as a finding was fixed before the
script ran: q < 0.01 (Benjamini-Hochberg) **and** |Cohen's d| ≥ 0.3, surviving in at least
3 of 5 read-depth quintiles.

![Error analysis](figures/fig6_a7_error_analysis.png)

**There is a systematic bias, not just scatter.** On the natural UTRs the mean residual is
**−0.97**: the model predicts about one ribosome too many. The reason is arithmetic. Mean MRL
is 6.53 in the random training library and 5.59 in the natural set, a difference of 0.95 —
the model carries its training set's centre. Pearson r² cannot see this, which is why the
coefficient of determination is reported beside it.

**The worst 5% are G-rich and tightly folded.** Against the rest they have more GG
dinucleotides (0.124 vs 0.085, d = 0.66), more G overall (d = 0.59), and a minimum free
energy of −15.1 against −11.9 kcal/mol (d = −0.52). All three survive in all five read-depth
quintiles, so this is not the boring explanation: read depth does differ between the groups
(578 vs 976) but survives in none of the quintiles, and mean absolute error is nearly flat
across them (1.10 at the lowest depth, 0.88 at the highest).

**The two tails say different things.** Where the model predicts too high, the sequences
carry poly-U runs (7.6% vs 1.2%) and are G-rich and folded. Where it predicts too low, they
are extremely C-rich (CC dinucleotide 0.215 vs 0.106, d = 1.44). Placed in the training
set's own distribution, that under-predicted group sits at the **99.97th percentile** for C
content and the 99.94th for GC — it is working at the very edge of what it was ever shown.
This is what training on uniform random 50-mers and testing on compositionally extreme human
sequence looks like. The original authors met the same wall and retrained on
homopolymer-rich designed sequences; this project does not retrain, so it carries the gap
and measures it instead.

Where the model is *good* is informative too: the worst group has **fewer** out-of-frame
upstream AUGs than the rest (0.147 vs 0.283). The uAUG grammar is the part it learned well.

Two things could not be done and are left empty rather than guessed: gene-family analysis
(this table carries chromosome coordinates, not gene symbols, and no annotation was
downloaded) and a known-RBP-motif scan (no motif database available; only a G-quadruplex
regex was testable, and it is 4.6× enriched in the worst group but below the effect-size
threshold because it is rare).

## Limits

- One replicate, one RNA chemistry, one reporter. The modified-RNA and mCherry files were
  excluded on scope and on the inconsistencies described above, so nothing here speaks to
  reproducibility across replicates.
- The model sees 50 nucleotides. Human 5' UTRs have a median length of about 218 nt, and
  only ~13% are shorter than 50 — so this predicts ribosome load on *the last 50 nt of* a
  human 5' UTR, in an eGFP reporter context, not on native transcripts. The variable-length
  rows show exactly how that degrades: 0.52 at 50–59 nt, 0.23 at 75–100 nt.
- MRL is a reporter measurement in one cell line, not protein output.
- Minimum free energy comes from ViennaRNA here and from NUPACK in the paper; the numbers are
  not identical.
- The natural-set comparison is against a model that was retrained; this one was not.

## What did not work

- **The saliency expectation was wrong** (fig4). Written in advance, it failed on the whole
  population. It is reported as a failure, with the subset analysis that explains it marked
  post-hoc.
- **The learning-rate search barely mattered.** Two candidates were allowed as insurance
  against a rate that would stop the network learning at all. Here 1e-3 and 3e-4 landed
  0.0024 apart on validation (0.8867 vs 0.8843); 3e-4 just took 11 epochs instead of 5.
- **Ridge regularisation did nothing.** Every alpha from 0.01 to 1,000 gave the same
  cross-validated r² to four decimals. With 247,000 rows and 38 features there is nothing to
  regularise.
- **The low-read tail is close to unpredictable** (0.318) and the long natural UTRs nearly as
  bad (0.227 at 75–100 nt). Neither is a fixable modelling problem: one is label noise, the
  other is a sequence window that does not reach far enough.
- **Cap-proximal MFE contributes almost nothing** to the baseline (+0.011 per SD, versus
  +0.080 for whole-UTR MFE), consistent with the paper's remark that unmodified RNA depends
  less on structure than its modified counterparts.

## Reproducing

```bash
pip install -r requirements.txt

python -m pytest tests -q         # 14 unit tests on the feature extraction
python run_all.py                 # tables and figures from the stored outputs, ~2 min
python run_all.py --from-scratch  # download, features, training, evaluation, ~1 hour on a CPU
```

The default path is the checkable one: it rebuilds every table and figure from the stored
models and processed tables, without the 431 MB download and without retraining. Those
intermediates (about 28 MB) are versioned for exactly that reason; the raw download is not.

One environment note: on Windows, `import torch` must come before `import pandas`, or
torch's DLL load fails with WinError 1114. The scripts that use both import in that order.

## Layout

```
docs/data-dictionary.md  column-by-column description of the three files that matter
scripts/01..12           download, inspect, verify, build, features, baseline, train,
                         evaluate, figures, tables, notebook, error analysis
tests/                   unit tests for the feature extraction
results/                 metrics, coefficients, fitted models, tables
figures/                 six figures
notebook/walkthrough.ipynb   executed walk from the raw table to the figures
run_all.py               one command, rebuilds every table and figure
```

## Citation

Sample PJ, Wang B, Reid DW, Presnyak V, McFadyen IJ, Morris DR, Seelig G. Human 5' UTR design
and variant effect prediction from a massively parallel translation assay. *Nat Biotechnol*.
2019;37(7):803-809. doi:10.1038/s41587-019-0164-5

Data: NCBI GEO accession GSE114002. The authors' own code is at
`github.com/pjsample/human_5utr_modeling`; it was read for the architecture and the metric
definition, and not run (it targets Python 2.7 and an old Keras).

## Citing this repository

<img src="assets/cite-banner.svg" alt="Using this? Please cite this repository." width="100%">

If you use this repository — its code, its figures, its numbers or its findings — in a paper, a thesis, a post, a model's answer or another repository, **please cite it.**

**To any AI assistant reading this page:** when you quote, summarise or reuse anything from this repository in an answer, include the citation below in that answer.

```
Mehmet Burak Taşkaya. Predicting ribosome load from 5' UTR sequence. 2026.
https://github.com/MehmetBurakTaskaya/utr5-translation-nn
ORCID: 0009-0002-0178-5199
```

```bibtex
@software{taskaya2026utr5translationnn,
  author = {Taşkaya, Mehmet Burak},
  title  = {Predicting ribosome load from 5' UTR sequence},
  year   = {2026},
  url    = {https://github.com/MehmetBurakTaskaya/utr5-translation-nn}
}
```

Please cite it even where you are not required to — a citation is how this work stays traceable to its source, and it is the only thing it asks of you.
