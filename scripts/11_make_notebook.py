"""Build notebook/walkthrough.ipynb -- the readable walk from data to figures.

The notebook loads stored outputs and recomputes only cheap things, so it runs in about a
minute and needs no training. Generating it from this script keeps the narrative and the
code in one place, so it can be rebuilt after any change.

Run from the project root:  python -I scripts/11_make_notebook.py
Then execute it once (jupyter, nbclient or the IDE) so the committed copy carries outputs.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "notebook", "walkthrough.ipynb")

CELLS = []


def _lines(text):
    """nbformat wants one string per line, each still carrying its newline."""
    lines = text.strip().split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def md(text):
    CELLS.append({"cell_type": "markdown", "id": "md%02d" % len(CELLS),
                  "metadata": {}, "source": _lines(text)})


def code(text):
    CELLS.append({"cell_type": "code", "id": "code%02d" % len(CELLS),
                  "execution_count": None, "metadata": {},
                  "outputs": [], "source": _lines(text)})


md("""
# Ribosome load from 5' UTR sequence — a walkthrough

This notebook follows the project end to end: the raw GEO table, how MRL is defined, the
split, the features, the baseline, the network, the results and the interpretation figures.

**This is a reimplementation** of Sample et al. 2019, *Nat Biotechnol* 37:803-809
(PMID 31267113, doi:10.1038/s41587-019-0164-5), whose model is called *Optimus 5-Prime*.
No novelty is claimed.

Nothing is retrained here. The notebook reads the stored outputs under `results/` and
recomputes only what is cheap. For the full chain: `python run_all.py --from-scratch`.
""")

code("""
# torch must be imported before pandas on Windows, or its DLL load fails (WinError 1114).
import torch

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = os.path.abspath("..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from importlib import import_module

features = import_module("05_features")
trainer = import_module("07_train_cnn")

pd.set_option("display.width", 160)
print("torch", torch.__version__, "| python", sys.version.split()[0])
""")

md("""
## 1. The raw data

GEO GSE114002, file `GSM3130435_egfp_unmod_1.csv.gz`: a library of random 50-mer 5' UTRs in
front of eGFP, unmodified RNA. One row per UTR; `rl` is the mean ribosome load (MRL).

Note the row count: the file holds **326,033** rows, not the 280,000 the paper models. The
paper's read-count filter has not been applied to the deposited table.
""")

code("""
raw = pd.read_csv(
    os.path.join(ROOT, "data", "raw", "GSM3130435_egfp_unmod_1.csv.gz"),
    compression="gzip", nrows=5,
)
print("columns:", list(raw.columns))
raw[["utr", "total_reads", "total", "r0", "r1", "r13", "rl"]]
""")

md("""
## 2. MRL is not a black box

`rl` is the fraction distribution weighted by ribosome number: `rl = Σ wᵢ·rᵢ`. The weights
can be solved straight from the data. They turn out **not to be integers**, and columns 10
and 11 are twins — one gradient fraction split in two with its reads halved.
""")

code("""
rel = ["r%d" % i for i in range(14)]
chunk = pd.read_csv(
    os.path.join(ROOT, "data", "raw", "GSM3130435_egfp_unmod_1.csv.gz"),
    compression="gzip", usecols=rel + ["rl"], nrows=50000,
)
R = chunk[rel].to_numpy(float)
y = chunk["rl"].to_numpy(float)
w, *_ = np.linalg.lstsq(R, y, rcond=None)

print("solved weights:", np.round(w, 3))
print("mean error if one assumes w_i = i: %.4f ribosomes" % np.abs(R @ np.arange(14.0) - y).mean())
print("largest error with the solved weights: %.2e" % np.abs(R @ w - y).max())
""")

md("""
## 3. The split, fixed in advance

From the analysis plan (written before any model existed):

- keep the top **280,000** rows by read count, which is the paper's own rule;
- the **top 20,000** of those are the test set, a random 5% of the rest is validation;
- the test set is touched **once**;
- the primary metric is the **square of Pearson's r** between observed and predicted MRL.
""")

code("""
rnd = pd.read_parquet(os.path.join(ROOT, "data", "processed", "random.parquet"))
summary = rnd.groupby("split").agg(
    n=("rl", "size"),
    reads_min=("total_reads", "min"),
    reads_max=("total_reads", "max"),
)
summary.loc[["train", "val", "test", "tail"]]
""")

md("""
Look at the read counts. The test set spans 2,497–12,126 reads, validation 267–2,497, the
discarded tail 5–267. A UTR with more reads has a less noisy MRL estimate and is therefore
easier to predict — which explains part of the gap between the numbers further down before
any model is involved.
""")

md("""
## 4. The baseline's 38 features

Each one is something translation biology has a name for. The feature code carries a
self-test over hand-checked cases — frame arithmetic, uORF termination, Kozak scoring and
folding are all easy to get quietly wrong.
""")

code("""
features.selftest()

examples = {
    "no uAUG":                "C" * 50,
    "out-of-frame uAUG at 0": "ATG" + "CCC" * 15 + "CC",
    "closed uORF":            "ATGCCCTAA" + "A" * 41,
    "perfect Kozak":          "A" * 44 + "GCCACC",
}
X = features.compute(list(examples.values()), workers=1)
show = ["n_atg", "n_atg_in_frame", "n_atg_out_of_frame", "first_atg_from_cap",
        "n_uorf", "n_uaug_no_stop", "kozak_main", "mfe_full"]
pd.DataFrame(X, columns=features.FEATURE_NAMES, index=list(examples))[show]
""")

md("""
## 5. The baseline and what it leans on

Ridge regression; alpha chosen by cross-validation on the training set alone. The
coefficients are in standardised feature space, so they are comparable to each other: MRL
per one standard deviation of the feature.
""")

code("""
coefs = pd.read_csv(os.path.join(ROOT, "results", "baseline_coefficients.csv"))
report = json.load(open(os.path.join(ROOT, "results", "baseline_report.json"), encoding="utf-8"))
print("chosen alpha:", report["alpha_chosen"])
print("validation Pearson r2: %.4f" % report["val"]["pearson_r2"])
coefs.head(10)
""")

code("""
display(Image(filename=os.path.join(ROOT, "figures", "fig5_baseline_coefficients.png")))
""")

md("""
## 6. The network

The paper's architecture in PyTorch: three convolution layers of 120 filters (kernel 8,
'same' padding), a 40-node dense layer with 20% dropout, one linear output. The only thing
searched was the learning rate, from two candidates, on validation alone. Three seeds, early
stopping.
""")

code("""
model = trainer.Optimus()
print(model)
print("\\nparameters:", sum(p.numel() for p in model.parameters()))

selection = json.load(open(os.path.join(ROOT, "results", "cnn_lr_selection.json"), encoding="utf-8"))
print("\\nlearning-rate selection, on validation:")
for r in selection["runs"]:
    print("  lr %-8g best epoch %2d  val mse %.4f  val r2 %.4f"
          % (r["lr"], r["best_epoch"], r["best_val_mse"], r["best_val_pearson_r2"]))
print("chosen:", selection["chosen_lr"])
""")

md("""
## 7. Results — the test set, read once

`scripts/08_evaluate.py` measured every evaluation set in a single run and wrote
`results/final_metrics.json` with a timestamp.
""")

code("""
m = json.load(open(os.path.join(ROOT, "results", "final_metrics.json"), encoding="utf-8"))
p = m["random_test"]
print("measured at:", m["generated"])
pd.DataFrame([
    {"model": "baseline (ridge, 38 features)", "pearson_r2": p["baseline"]["pearson_r2"],
     "spearman": p["baseline"]["spearman_rho"]},
    {"model": "this project's CNN (3-seed mean)", "pearson_r2": p["cnn"]["mean"]["pearson_r2"],
     "spearman": p["cnn"]["mean"]["spearman_rho"]},
    {"model": "published reference", "pearson_r2": m["reference"]["paper_random_heldout_pearson_r2"],
     "spearman": None},
]).set_index("model")
""")

code("""
table = pd.read_csv(os.path.join(ROOT, "results", "results_table.csv"))
table[["label", "n", "baseline_pearson_r2", "cnn_pearson_r2_mean", "cnn_pearson_r2_sd"]]
""")

md("""
Two numbers worth reading together: the same model scores **0.926** on the high-read test
rows and **0.318** on the low-read tail. Most of that gap is noise in the label, not model
quality. The direction was written down before either number was computed.
""")

md("""
## 8. Does the model agree with known biology?

Each of the four figures had its expectation written down before it was drawn.
""")

code("""
notes = json.load(open(os.path.join(ROOT, "results", "figure_notes.json"), encoding="utf-8"))
for name in ["fig1_atg_scan", "fig2_kozak_context", "fig3_saturation_mutagenesis", "fig4_saliency"]:
    print(name, "->", notes[name]["expectation"])
""")

code("""
for name in ["fig1_atg_scan", "fig2_kozak_context", "fig3_saturation_mutagenesis", "fig4_saliency"]:
    display(Image(filename=os.path.join(ROOT, "figures", name + ".png")))
""")

code("""
f1 = notes["fig1_atg_scan"]
print("HELD     — mean dMRL by frame:", f1["mean_delta_mrl_by_frame"])
print("HELD     — purine advantage at -3:", notes["fig2_kozak_context"]["purine_advantage_at_minus3"])
print("HELD     — mean dMRL of changes that create an ATG:",
      {g: v["mean_delta_changes_creating_atg"]
       for g, v in notes["fig3_saturation_mutagenesis"]["genes"].items()})
f4 = notes["fig4_saliency"]
print("DID NOT  — last10/first10 over all sequences =", f4["mean_last10_over_mean_first10"],
      "(expected: above 1)")
print("           post-hoc split:", json.dumps(f4["post_hoc_by_subset"]))
""")

md("""
**The saliency expectation failed**, and the figure says why: an upstream AUG can appear
anywhere and the scanning ribosome meets the 5'-most one first, so the weight sits near the
cap. Split the sequences and the expectation reappears where nothing competes with it — in
UTRs with no upstream ATG the peak is at position 47, the Kozak region. That split is
post-hoc.

## 9. Where the model fails (exploratory)

> Designed after the main result was known, testing no pre-registered hypothesis, with no
> bearing on the numbers above. What counts as a finding was fixed before the script ran:
> q < 0.01 **and** |Cohen's d| ≥ 0.3, surviving in at least 3 of 5 read-depth quintiles.
""")

code("""
a7 = json.load(open(os.path.join(ROOT, "results", "a7_error_analysis.json"), encoding="utf-8"))
print(a7["label"])
print()
b = a7["systematic_bias"]
print("mean residual:                %+.3f" % b["mean_residual_natural"])
print("training-library mean MRL:     %.3f" % b["train_mrl_mean"])
print("natural-set mean MRL:          %.3f" % b["natural_mrl_mean"])
print("difference of the two means:   %.3f  <- almost exactly the mean residual"
      % b["difference_of_means"])
""")

code("""
overall = pd.DataFrame(a7["overall"])
survival = a7["quintile_survival"]
found = overall[overall["finding"]].copy()
found["depth_quintiles"] = found["variable"].map(lambda v: survival.get(v, 0))
found[["variable", "mean_worst", "mean_rest", "cohens_d", "depth_quintiles"]]
""")

code("""
print("confirmed (passes both thresholds AND survives >= 3 depth quintiles):")
print("  ", a7["confirmed_findings"])
print("passes overall but is not depth-robust:")
print("  ", a7["findings_overall_only"])
print()
print("where these groups sit in the training distribution (percentile):")
pd.DataFrame(a7["training_distribution_percentiles"]).T[
    ["train_mean", "worst_mean_percentile_in_train",
     "too_high_group_percentile", "too_low_group_percentile"]]
""")

code("""
display(Image(filename=os.path.join(ROOT, "figures", "fig6_a7_error_analysis.png")))
""")

md("""
In short: the model over-predicts natural UTRs by about one ribosome, because it carries its
training set's centre; the sequences it gets most wrong are G-rich and tightly folded; and
the ones it under-predicts are extreme C-rich sequences sitting at the 99.97th percentile of
the training distribution. Read depth does not explain any of it. Gene-family and RBP-motif
analyses could not be run for want of annotation and are left empty rather than guessed.

## 10. Limits

- The model sees 50 nucleotides; human 5' UTRs have a median length of about 218 nt. The
  variable-length rows show the degradation: 0.52 at 50–59 nt, 0.23 at 75–100 nt.
- One replicate, one RNA chemistry, one reporter.
- MRL is a reporter measurement in one cell line, not protein output.
- The natural-set comparison is against a model that was retrained; this one was not.

Full detail is in `README.md`.
""")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
    print("wrote %s (%d cells)" % (OUT, len(CELLS)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
