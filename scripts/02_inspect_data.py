"""Inspect every GSE114002 CSV and write a column-by-column summary.

Reads each file in chunks with every column as text, so nothing is silently coerced and
memory stays low (the machine has ~2.5 GB free). For each column it records how many
values are present and missing, whether the column is numeric, its range, the string
length range, and the distinct values when the column is categorical.

Writes results/column_summary.json, which docs/data-dictionary.md is written from.

Run from the project root:  python -I scripts/02_inspect_data.py
"""

import collections
import json
import math
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "results", "column_summary.json")

CHUNK = 100_000
MAX_DISTINCT = 40          # a column with more distinct values is not treated as categorical
SEQ_ALPHABET_CAP = 24      # stop collecting characters after this many distinct ones


class ColumnStats:
    def __init__(self):
        self.n_present = 0
        self.n_missing = 0
        self.n_not_numeric = 0
        self.numeric_min = math.inf
        self.numeric_max = -math.inf
        self.numeric_sum = 0.0
        self.n_numeric = 0
        self.len_min = math.inf
        self.len_max = -math.inf
        self.distinct = collections.Counter()
        self.too_many_distinct = False
        self.alphabet = set()
        self.alphabet_overflow = False
        self.examples = []

    def update(self, values):
        """values: a pandas Series of strings, missing values as NaN."""
        missing = values.isna()
        self.n_missing += int(missing.sum())
        present = values[~missing].astype(str)
        self.n_present += len(present)
        if len(present) == 0:
            return

        lengths = present.str.len()
        self.len_min = min(self.len_min, int(lengths.min()))
        self.len_max = max(self.len_max, int(lengths.max()))

        numeric = pd.to_numeric(present, errors="coerce")
        bad = numeric.isna()
        self.n_not_numeric += int(bad.sum())
        good = numeric[~bad]
        if len(good):
            self.n_numeric += len(good)
            self.numeric_min = min(self.numeric_min, float(good.min()))
            self.numeric_max = max(self.numeric_max, float(good.max()))
            self.numeric_sum += float(good.sum())

        if not self.too_many_distinct:
            self.distinct.update(present.values.tolist())
            if len(self.distinct) > MAX_DISTINCT:
                self.too_many_distinct = True
                self.distinct = collections.Counter()

        if not self.alphabet_overflow and self.len_max >= 10:
            self.alphabet |= set("".join(present.head(200).values.tolist()))
            if len(self.alphabet) > SEQ_ALPHABET_CAP:
                self.alphabet_overflow = True

        if len(self.examples) < 2:
            self.examples.append(present.iloc[0][:60])

    def report(self):
        d = {
            "n_present": self.n_present,
            "n_missing": self.n_missing,
            "all_numeric": self.n_present > 0 and self.n_not_numeric == 0,
            "n_not_numeric": self.n_not_numeric,
            "len_min": None if self.len_min is math.inf else self.len_min,
            "len_max": None if self.len_max == -math.inf else self.len_max,
            "examples": self.examples,
        }
        if self.n_numeric:
            d["min"] = self.numeric_min
            d["max"] = self.numeric_max
            d["mean"] = self.numeric_sum / self.n_numeric
        if not self.too_many_distinct and self.distinct:
            d["distinct"] = dict(self.distinct.most_common(MAX_DISTINCT))
        if self.alphabet and not self.alphabet_overflow:
            d["alphabet"] = "".join(sorted(self.alphabet))
        return d


def inspect(path):
    t0 = time.time()
    stats = {}
    columns = None
    n_rows = 0
    reader = pd.read_csv(
        path, chunksize=CHUNK, dtype=str, keep_default_na=False,
        na_values=[""], compression="gzip", low_memory=False,
    )
    for chunk in reader:
        if columns is None:
            columns = list(chunk.columns)
            stats = {c: ColumnStats() for c in columns}
        n_rows += len(chunk)
        for c in columns:
            stats[c].update(chunk[c])
    return {
        "file": os.path.basename(path),
        "bytes_compressed": os.path.getsize(path),
        "n_rows": n_rows,
        "n_columns": len(columns or []),
        "columns": columns or [],
        "column_stats": {c: s.report() for c, s in stats.items()},
        "seconds": round(time.time() - t0, 1),
    }


def main():
    files = sorted(f for f in os.listdir(RAW) if f.endswith(".csv.gz"))
    if not files:
        raise SystemExit("no CSV.gz in %s -- run 01_download_data.py first" % RAW)
    out = {"generated": time.strftime("%Y-%m-%d %H:%M"), "files": []}
    for name in files:
        print("inspecting", name, flush=True)
        info = inspect(os.path.join(RAW, name))
        print("  %d rows x %d columns in %.0f s" % (info["n_rows"], info["n_columns"], info["seconds"]), flush=True)
        print("  columns:", ", ".join(info["columns"]), flush=True)
        out["files"].append(info)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("\nwrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
