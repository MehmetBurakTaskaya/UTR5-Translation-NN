"""Turn results/final_metrics.json into the tables the report and the README use.

Writes:
  results/results_table.md    the headline three-row table plus every evaluation set
  results/results_table.csv   the same numbers, one row per (set, model)

Reads stored outputs only -- no model is loaded and nothing is recomputed, so this is the
part of the single command that is always cheap.

Run from the project root:  python -I scripts/10_tables.py
"""

import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

# Evaluation set -> how it should read in the report.
SET_LABELS = [
    ("random_test", "Random held-out, top 20,000 by reads (primary)"),
    ("random_tail", "Random low-read tail, 46,033 rows (never trained on)"),
    ("natural_top25k", "Natural human + SNV, top 25,000 by reads"),
    ("natural_all", "Natural human + SNV, all rows"),
    ("varlen_human_all", "Variable-length human UTRs, last 50 nt"),
    ("varlen_human_50_59", "    of length 50-59 nt"),
    ("varlen_human_60_74", "    of length 60-74 nt"),
    ("varlen_human_75_100", "    of length 75-100 nt"),
]


def fmt(x):
    return "-" if x is None else ("%.3f" % x)


def main():
    with open(os.path.join(RESULTS, "final_metrics.json"), encoding="utf-8") as fh:
        m = json.load(fh)

    ref = m["reference"]
    primary = m["random_test"]
    cnn_mean = primary["cnn"]["mean"]["pearson_r2"]
    cnn_sd = primary["cnn"]["sd"]["pearson_r2"]
    verdict = ("reproduced" if cnn_mean >= ref["pass_mark"]
               else "close, not reproduced" if cnn_mean >= 0.85
               else "not reproduced")

    lines = []
    lines.append("# Results\n")
    lines.append("Measured on %s. The test set was read once, by `scripts/08_evaluate.py`.\n"
                 % m["generated"])
    lines.append("## Headline: random held-out set, n = %d\n" % primary["baseline"]["n"])
    lines.append("| Model | Pearson r2 | Spearman rho |")
    lines.append("|---|---|---|")
    lines.append("| Interpretable baseline (ridge, 38 features) | %s | %s |"
                 % (fmt(primary["baseline"]["pearson_r2"]), fmt(primary["baseline"]["spearman_rho"])))
    lines.append("| This project's CNN (mean of %d seeds, sd %.4f) | %s | %s |"
                 % (len(m["seeds"]), cnn_sd, fmt(cnn_mean), fmt(primary["cnn"]["mean"]["spearman_rho"])))
    lines.append("| Published reference (Sample et al. 2019) | %s | - |"
                 % fmt(ref["paper_random_heldout_pearson_r2"]))
    lines.append("")
    lines.append("Pass mark set in advance: Pearson r2 >= %.2f. Verdict: **%s**.\n"
                 % (ref["pass_mark"], verdict))
    lines.append("For scale, the paper's own position-specific k-mer linear model reaches "
                 "%.2f on its test set.\n" % ref["paper_kmer_linear_model"])

    lines.append("## Every evaluation set\n")
    lines.append("| Evaluation set | n | Baseline r2 | CNN r2 (mean) | CNN r2 (sd) | CNN Spearman |")
    lines.append("|---|---|---|---|---|---|")
    rows = []
    for key, label in SET_LABELS:
        if key not in m:
            continue
        b, c = m[key]["baseline"], m[key]["cnn"]
        lines.append("| %s | %d | %s | %s | %.4f | %s |"
                     % (label, b["n"], fmt(b["pearson_r2"]), fmt(c["mean"]["pearson_r2"]),
                        c["sd"]["pearson_r2"], fmt(c["mean"]["spearman_rho"])))
        rows.append({"set": key, "label": label.strip(), "n": b["n"],
                     "baseline_pearson_r2": b["pearson_r2"],
                     "cnn_pearson_r2_mean": c["mean"]["pearson_r2"],
                     "cnn_pearson_r2_sd": c["sd"]["pearson_r2"],
                     "baseline_r2_score": b["r2_score"],
                     "cnn_r2_score_mean": c["mean"]["r2_score"],
                     "baseline_spearman": b["spearman_rho"],
                     "cnn_spearman_mean": c["mean"]["spearman_rho"]})
    lines.append("")
    lines.append("The paper reports %.3f on the natural top-25,000 set, with a model that was "
                 "additionally retrained on homopolymer-rich designed sequences; this project "
                 "does not retrain, so the two natural-set numbers are not like for like.\n"
                 % ref["paper_natural_top25k_pearson_r2"])

    v = m.get("variant_log2_change")
    if v:
        lines.append("## Variant effect: log2 change in MRL between a variant and its wild type\n")
        lines.append("Pairs are joined on the wild-type sequence (`mother`); see addendum 1 of "
                     "the README. %d pairs here against the %d the paper reports -- the paper "
                     "does not describe its pairing in detail, so this is an uncertainty rather "
                     "than a disagreement.\n" % (v["n_pairs"], v["paper_reports_n_pairs"]))
        lines.append("| Subset | n | Baseline r2 | CNN r2 (mean) | Paper |")
        lines.append("|---|---|---|---|---|")
        for key, label, paper in (
            ("all_pairs", "All pairs", v.get("paper_all_pairs_r2")),
            ("single_nucleotide_only", "Single-nucleotide changes only", None),
            ("abs_log2_change_over_0.5", "Absolute log2 change above 0.5",
             v.get("paper_large_change_r2")),
        ):
            if key not in v:
                continue
            lines.append("| %s | %d | %s | %s | %s |"
                         % (label, v[key]["baseline"]["n"], fmt(v[key]["baseline"]["pearson_r2"]),
                            fmt(v[key]["cnn"]["mean"]["pearson_r2"]), fmt(paper)))
            rows.append({"set": "variant_" + key, "label": label,
                         "n": v[key]["baseline"]["n"],
                         "baseline_pearson_r2": v[key]["baseline"]["pearson_r2"],
                         "cnn_pearson_r2_mean": v[key]["cnn"]["mean"]["pearson_r2"],
                         "cnn_pearson_r2_sd": v[key]["cnn"]["sd"]["pearson_r2"],
                         "baseline_r2_score": v[key]["baseline"]["r2_score"],
                         "cnn_r2_score_mean": v[key]["cnn"]["mean"]["r2_score"],
                         "baseline_spearman": v[key]["baseline"]["spearman_rho"],
                         "cnn_spearman_mean": v[key]["cnn"]["mean"]["spearman_rho"]})
        lines.append("")

    lines.append("## Per seed, primary set\n")
    lines.append("| Seed | Pearson r2 | Spearman rho |")
    lines.append("|---|---|---|")
    for seed, mm in primary["cnn"]["per_seed"].items():
        lines.append("| %s | %s | %s |" % (seed, fmt(mm["pearson_r2"]), fmt(mm["spearman_rho"])))
    lines.append("")
    lines.append("Learning rate %g, chosen on validation from two candidates; "
                 "ridge alpha %g, chosen by cross-validation on the training set.\n"
                 % (m["chosen_lr"], m["baseline_alpha"]))

    md_path = os.path.join(RESULTS, "results_table.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    csv_path = os.path.join(RESULTS, "results_table.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n".join(lines))
    print("wrote", md_path)
    print("wrote", csv_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
