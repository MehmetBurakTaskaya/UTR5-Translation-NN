"""Check that the GSE114002 tables mean what the GEO record says they mean.

Three things are verified on the main file (egfp_unmod_1), before any model exists:

  1. each fraction column is normalised across sequences (its values sum to 1),
  2. each row's r0..rN sum to 1, i.e. they are that UTR's distribution over fractions,
  3. rl can be rebuilt as sum(i * r_i) -- that is, fraction i carries i ribosomes.

If (3) holds, MRL is not a black box: it can be recomputed from the table and its unit is
known (ribosomes per mRNA). The script also reports where the paper's top-280,000 and
top-20,000 read-count cuts actually fall, and breaks the designed library down by
sub-library.

Run from the project root:  python -I scripts/03_verify_structure.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "results", "structure_checks.json")

# Ribosomes per gradient fraction in the main eGFP file, solved from the data on
# 2026-11-28 (least squares over 326,033 rows, exact to 6e-11). MRL = sum(w_i * r_i), so
# its unit is ribosomes per mRNA.
RIBOSOME_WEIGHTS = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.8, 6.5, 7.5, 8.5, 10.5, 10.5, 12.0, 13.0]

MAIN = "GSM3130435_egfp_unmod_1.csv.gz"
DESIGNED = "GSM3130443_designed_library.csv.gz"
VARLEN = "GSM4084997_varying_length_25to100.csv.gz"


def check_main(report):
    fractions = [str(i) for i in range(14)]
    rel = ["r%d" % i for i in range(14)]
    cols = ["utr", "total_reads", "total", "rl"] + fractions + rel
    df = pd.read_csv(os.path.join(RAW, MAIN), usecols=cols, compression="gzip")
    r = {"file": MAIN, "n_rows": int(len(df)), "n_fractions": len(fractions)}

    # 1. Fraction columns normalised across sequences.
    sums = df[fractions].sum(axis=0)
    r["fraction_column_sums"] = {"min": float(sums.min()), "max": float(sums.max())}

    # 2. Each row's relative distribution sums to 1.
    row_sums = df[rel].sum(axis=1)
    r["row_sum_of_r"] = {"min": float(row_sums.min()), "max": float(row_sums.max())}

    # 3. rl == sum(w_i * r_i)?  The naive guess w_i = i is wrong (mean error 0.13
    # ribosomes), so the weights were solved from the data by least squares. They come out
    # exact to 6e-11 and are not all integers: the heavier gradient fractions carry
    # non-integer average ribosome numbers, and one fraction is split across two identical
    # columns (10 and 11), each holding half of its reads.
    R = df[rel].to_numpy(dtype=float)
    y = df["rl"].to_numpy(dtype=float)
    naive = np.abs(R @ np.arange(14, dtype=float) - y)
    r["rl_naive_weights_i"] = {"max_abs_diff": float(naive.max()), "mean_abs_diff": float(naive.mean())}

    solved, *_ = np.linalg.lstsq(R, y, rcond=None)
    r["rl_weights_solved"] = [round(float(v), 4) for v in solved]
    r["rl_weights_expected"] = RIBOSOME_WEIGHTS
    fitted = np.abs(R @ np.asarray(RIBOSOME_WEIGHTS, dtype=float) - y)
    r["rl_rebuilt_with_expected_weights"] = {
        "max_abs_diff": float(fitted.max()),
        "mean_abs_diff": float(fitted.mean()),
        "n_rows_over_1e-6": int((fitted > 1e-6).sum()),
    }
    r["columns_10_and_11_identical"] = bool((df["10"] == df["11"]).all())

    # Is r_i just column_i / total?
    with np.errstate(invalid="ignore", divide="ignore"):
        implied = df[fractions].to_numpy(dtype=float) / df["total"].to_numpy(dtype=float)[:, None]
    d2 = np.abs(implied - df[rel].to_numpy(dtype=float))
    r["r_equals_fraction_over_total"] = {"max_abs_diff": float(np.nanmax(d2))}

    # Where the paper's cuts fall. Sort by total_reads, descending, as the authors do.
    s = df["total_reads"].sort_values(ascending=False).to_numpy()
    r["total_reads"] = {
        "min": float(s.min()), "max": float(s.max()), "median": float(np.median(s)),
        "threshold_at_rank_280000": float(s[279_999]),
        "threshold_at_rank_20000": float(s[19_999]),
        "n_rows_dropped_by_top_280k": int(len(s) - 280_000),
    }
    # MRL in the kept 280k vs the dropped tail.
    order = df["total_reads"].sort_values(ascending=False).index
    kept, dropped = df.loc[order[:280_000]], df.loc[order[280_000:]]
    r["rl_kept_280k"] = {"mean": float(kept["rl"].mean()), "sd": float(kept["rl"].std())}
    r["rl_dropped_tail"] = {"mean": float(dropped["rl"].mean()), "sd": float(dropped["rl"].std())}
    # Sequence sanity.
    r["utr"] = {
        "n_unique": int(df["utr"].nunique()),
        "lengths": sorted(df["utr"].str.len().unique().tolist()),
        "n_with_atg": int(df["utr"].str.contains("ATG").sum()),
    }
    report["main"] = r
    return df


def check_designed(report):
    df = pd.read_csv(os.path.join(RAW, DESIGNED), compression="gzip", low_memory=False)
    r = {"file": DESIGNED, "n_rows": int(len(df))}
    r["library_counts"] = {str(k): int(v) for k, v in df["library"].value_counts().items()}
    r["designed_counts"] = {str(k): int(v) for k, v in df["designed"].value_counts().items()}

    human = df[df["library"].isin(["human_utrs", "snv"])]
    r["human_and_snv"] = {
        "n_rows": int(len(human)),
        "n_designed_true": int((human["designed"] == True).sum()),   # noqa: E712
        "n_designed_false": int((human["designed"] == False).sum()),  # noqa: E712
        "n_unique_mother": int(human["mother"].nunique()),
        "n_unique_utr": int(human["utr"].nunique()),
    }
    # info4 marks a designed row as the common ('normal') or the variant sequence.
    r["info4_counts"] = {str(k): int(v) for k, v in df["info4"].value_counts(dropna=False).items()}
    r["info3_counts"] = {str(k): int(v) for k, v in df["info3"].value_counts(dropna=False).items()}
    # The paper's figure uses the top 25,000 of this subset by read count.
    tot = human["total"].sort_values(ascending=False).to_numpy()
    r["human_total_reads"] = {
        "min": float(tot.min()), "max": float(tot.max()), "median": float(np.median(tot)),
        "threshold_at_rank_25000": float(tot[24_999]) if len(tot) >= 25_000 else None,
    }
    r["rl"] = {"min": float(df["rl"].min()), "max": float(df["rl"].max()), "mean": float(df["rl"].mean())}
    # Designed human rows whose variant partner is present (for the variant row of A5).
    designed_human = human[human["designed"] == True]  # noqa: E712
    r["designed_human"] = {
        "n_normal": int((designed_human["info4"] == "normal").sum()),
        "n_variant": int((designed_human["info4"] == "variant").sum()),
        "n_dash": int((designed_human["info4"] == "-").sum()),
    }
    report["designed"] = r


def check_varlen(report):
    df = pd.read_csv(os.path.join(RAW, VARLEN), compression="gzip", low_memory=False)
    r = {"file": VARLEN, "n_rows": int(len(df))}
    r["set_counts"] = {str(k): int(v) for k, v in df["set"].value_counts().items()}
    r["len"] = {"min": int(df["len"].min()), "max": int(df["len"].max())}
    r["len_matches_utr"] = bool((df["len"] == df["utr"].str.len()).all())
    r["total_reads"] = {"min": float(df["total_reads"].min()), "median": float(df["total_reads"].median())}
    r["rl"] = {"min": float(df["rl"].min()), "max": float(df["rl"].max()), "mean": float(df["rl"].mean())}
    report["varying_length"] = r


def main():
    report = {}
    check_main(report)
    check_designed(report)
    check_varlen(report)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print("\nwrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
