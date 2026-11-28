"""Build the three analysis tables the analysis plan defines (see the README).

  data/processed/random.parquet   the random 50-mer library: top 280,000 by total_reads,
                                  with a split column (train / val / test) and the
                                  low-read tail kept separately as split == 'tail'
  data/processed/natural.parquet  the designed library's human_utrs + snv rows (50,600)
  data/processed/varlen.parquet   the variable-length file's human rows (16,739)

Nothing here looks at MRL to decide anything: the split is made from read counts alone,
exactly as the paper does, and the test rows are written out but never read again until A5.

Run from the project root:  python -I scripts/04_build_dataset.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")

MAIN = "GSM3130435_egfp_unmod_1.csv.gz"
DESIGNED = "GSM3130443_designed_library.csv.gz"
VARLEN = "GSM4084997_varying_length_25to100.csv.gz"

# M2 / M3 of the rule.
N_KEEP = 280_000
N_TEST = 20_000
VAL_FRACTION = 0.05
SEED = 1337
ALPHABET = set("ACGT")
UTR_LEN = 50


def valid_sequences(s):
    ok_len = s.str.len() == UTR_LEN
    ok_alpha = s.str.replace("[ACGT]", "", regex=True).str.len() == 0
    return ok_len & ok_alpha


def build_random(report):
    df = pd.read_csv(
        os.path.join(RAW, MAIN), usecols=["utr", "total_reads", "rl"], compression="gzip"
    )
    report["random_rows_in_file"] = int(len(df))

    ok = valid_sequences(df["utr"])
    report["random_rows_dropped_invalid_sequence"] = int((~ok).sum())
    df = df[ok]

    # M2: top 280,000 by read count. Ties at the boundary are broken by the file's own
    # order, which is how a stable sort behaves -- recorded so the choice is not silent.
    df = df.sort_values("total_reads", ascending=False, kind="stable").reset_index(drop=True)
    boundary = float(df["total_reads"].iloc[N_KEEP - 1])
    n_at_boundary = int((df["total_reads"] == boundary).sum())
    kept = df.iloc[:N_KEEP].copy()
    tail = df.iloc[N_KEEP:].copy()
    report["threshold_total_reads"] = boundary
    report["n_rows_with_boundary_read_count"] = n_at_boundary
    report["n_tail"] = int(len(tail))

    # M3: the top 20,000 are the test set; a random 5% of the rest is validation.
    kept["split"] = "train"
    kept.loc[kept.index[:N_TEST], "split"] = "test"
    rest = kept.index[N_TEST:]
    rng = np.random.default_rng(SEED)
    n_val = int(round(len(rest) * VAL_FRACTION))
    val_idx = rng.choice(np.asarray(rest), size=n_val, replace=False)
    kept.loc[val_idx, "split"] = "val"
    tail["split"] = "tail"

    out = pd.concat([kept, tail], ignore_index=True)
    report["random_split_counts"] = {k: int(v) for k, v in out["split"].value_counts().items()}
    report["random_split_read_ranges"] = {
        k: {"min": float(g["total_reads"].min()), "max": float(g["total_reads"].max())}
        for k, g in out.groupby("split")
    }
    # Written for the record only; A5 is the one moment the test rows are read.
    report["random_split_rl_mean_EXCEPT_TEST"] = {
        k: round(float(g["rl"].mean()), 4)
        for k, g in out.groupby("split") if k != "test"
    }
    out.to_parquet(os.path.join(PROC, "random.parquet"), index=False)
    return out


def build_natural(report):
    df = pd.read_csv(os.path.join(RAW, DESIGNED), compression="gzip", low_memory=False)
    cols = ["utr", "rl", "total", "library", "designed", "mother", "id",
            "info1", "info2", "info3", "info4"]
    nat = df.loc[df["library"].isin(["human_utrs", "snv"]), cols].copy()
    ok = valid_sequences(nat["utr"])
    report["natural_rows_dropped_invalid_sequence"] = int((~ok).sum())
    nat = nat[ok].reset_index(drop=True)

    nat = nat.sort_values("total", ascending=False, kind="stable").reset_index(drop=True)
    nat["top25k"] = False
    nat.loc[nat.index[:25_000], "top25k"] = True

    report["natural_rows"] = int(len(nat))
    report["natural_threshold_total_at_25000"] = float(nat["total"].iloc[24_999])
    report["natural_library_counts"] = {k: int(v) for k, v in nat["library"].value_counts().items()}
    report["natural_designed_counts"] = {str(k): int(v) for k, v in nat["designed"].value_counts().items()}
    report["natural_info4_counts"] = {
        str(k): int(v) for k, v in nat["info4"].value_counts(dropna=False).items()
    }
    nat.to_parquet(os.path.join(PROC, "natural.parquet"), index=False)
    return nat


def build_varlen(report):
    df = pd.read_csv(os.path.join(RAW, VARLEN), compression="gzip", low_memory=False)
    v = df.loc[df["set"] == "human", ["utr", "rl", "total_reads", "len"]].copy()
    report["varlen_human_rows"] = int(len(v))
    report["varlen_shorter_than_50"] = int((v["len"] < UTR_LEN).sum())
    # M8(c): the model sees 50 nt, so take the 50 nt closest to the CDS. Shorter UTRs are
    # left out of that measurement and counted here.
    v["utr50"] = v["utr"].str[-UTR_LEN:]
    v["usable"] = v["len"] >= UTR_LEN
    bins = [(50, 59), (60, 74), (75, 100)]
    report["varlen_usable_by_bin"] = {
        "%d-%d" % (lo, hi): int(((v["len"] >= lo) & (v["len"] <= hi)).sum()) for lo, hi in bins
    }
    v.to_parquet(os.path.join(PROC, "varlen.parquet"), index=False)
    return v


def main():
    os.makedirs(PROC, exist_ok=True)
    report = {}
    build_random(report)
    build_natural(report)
    build_varlen(report)
    path = os.path.join(ROOT, "results", "dataset_report.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print("\nwrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
