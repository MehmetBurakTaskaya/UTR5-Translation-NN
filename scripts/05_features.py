"""The baseline's 38 interpretable features, exactly as the frozen rule lists them (M6).

Every feature is something translation biology has a name for, so the ridge coefficients
can be read against known biology in A6. The library's 5' UTR is 50 nt of random sequence
followed immediately by the eGFP start codon, so position 50 is the main AUG's A: an
upstream AUG at index i is in frame with the CDS when (50 - i) % 3 == 0, and the main
start's Kozak context is the UTR's own last six nucleotides.

Usage (from the project root):
    python -I scripts/05_features.py --selftest
    python -I scripts/05_features.py --input data/processed/random.parquet \
        --column utr --output data/processed/features_random.parquet --workers 4
    python -I scripts/05_features.py --timing 2000
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import RNA

UTR_LEN = 50
CDS_START = 50
STOPS = ("TAA", "TAG", "TGA")
NUCS = "ACGT"
DINUCS = [a + b for a in NUCS for b in NUCS]
# gccRccAUGG: the consensus at positions -6..-1 before the A of the start codon.
KOZAK_MINUS = ["G", "C", "C", "R", "C", "C"]

FEATURE_NAMES = (
    ["frac_%s" % n for n in NUCS]
    + ["frac_%s" % d for d in DINUCS]
    + [
        "gc_fraction",
        "gc_last10",
        "n_atg",
        "n_atg_in_frame",
        "n_atg_out_of_frame",
        "first_atg_from_cap",
        "last_atg_to_cds",
        "n_uorf",
        "n_uaug_no_stop",
        "longest_uorf_nt",
        "kozak_main",
        "kozak_uaug_max",
        "kozak_uaug_cap_proximal",
        "mfe_full",
        "mfe_cap25",
        "longest_homopolymer",
        "has_poly_u6",
        "has_poly_g6",
    ]
)


def kozak_score(seq, start):
    """Matches to gccRcc at positions -6..-1 before `start` (the A of the codon)."""
    score = 0
    for offset in range(1, len(KOZAK_MINUS) + 1):   # offset 1 == position -1
        pos = start - offset
        if pos < 0:
            continue
        base = seq[pos]
        want = KOZAK_MINUS[len(KOZAK_MINUS) - offset]
        if want == "R":
            score += base in ("A", "G")
        else:
            score += base == want
    return score


def longest_run(seq):
    best = run = 1
    for i in range(1, len(seq)):
        run = run + 1 if seq[i] == seq[i - 1] else 1
        if run > best:
            best = run
    return best


def atg_positions(seq):
    out, i = [], seq.find("ATG")
    while i != -1:
        out.append(i)
        i = seq.find("ATG", i + 1)
    return out


def uorf_lengths(seq, starts):
    """For each uAUG: the uORF length in nt if it stops inside the UTR, else None."""
    lengths = []
    for i in starts:
        stop_at = None
        j = i
        while j + 3 <= UTR_LEN:
            if seq[j:j + 3] in STOPS:
                stop_at = j + 3
                break
            j += 3
        lengths.append(None if stop_at is None else stop_at - i)
    return lengths


def features_one(seq):
    n = len(seq)
    counts = {b: seq.count(b) for b in NUCS}
    row = [counts[b] / n for b in NUCS]

    di = {d: 0 for d in DINUCS}
    for i in range(n - 1):
        pair = seq[i:i + 2]
        if pair in di:
            di[pair] += 1
    denom = n - 1
    row += [di[d] / denom for d in DINUCS]

    row.append((counts["G"] + counts["C"]) / n)
    last10 = seq[-10:]
    row.append((last10.count("G") + last10.count("C")) / len(last10))

    starts = atg_positions(seq)
    in_frame = [i for i in starts if (CDS_START - i) % 3 == 0]
    row.append(len(starts))
    row.append(len(in_frame))
    row.append(len(starts) - len(in_frame))
    row.append(float(starts[0]) if starts else float(UTR_LEN))
    row.append(float(CDS_START - starts[-1]) if starts else float(UTR_LEN))

    lengths = uorf_lengths(seq, starts)
    closed = [L for L in lengths if L is not None]
    row.append(len(closed))
    row.append(len(lengths) - len(closed))
    row.append(float(max(closed)) if closed else 0.0)

    row.append(float(kozak_score(seq, CDS_START)))
    uaug_scores = [kozak_score(seq, i) for i in starts]
    row.append(float(max(uaug_scores)) if uaug_scores else 0.0)
    row.append(float(uaug_scores[0]) if uaug_scores else 0.0)

    rna = seq.replace("T", "U")
    row.append(float(RNA.fold(rna)[1]))
    row.append(float(RNA.fold(rna[:25])[1]))

    row.append(float(longest_run(seq)))
    row.append(1.0 if "TTTTTT" in seq else 0.0)
    row.append(1.0 if "GGGGGG" in seq else 0.0)
    return row


def features_chunk(seqs):
    return [features_one(s) for s in seqs]


def compute(seqs, workers):
    if workers <= 1:
        rows = features_chunk(seqs)
    else:
        size = max(1, len(seqs) // (workers * 8))
        chunks = [seqs[i:i + size] for i in range(0, len(seqs), size)]
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(features_chunk, chunks):
                rows.extend(part)
    return np.asarray(rows, dtype=np.float32)


def selftest():
    """Hand-checked cases. A failure here means the features do not mean what M6 says."""
    # No ATG anywhere; 50 nt of C with a G at the very end.
    seq = "C" * 49 + "G"
    f = dict(zip(FEATURE_NAMES, features_one(seq)))
    assert f["n_atg"] == 0 and f["n_uorf"] == 0, f
    assert f["first_atg_from_cap"] == 50 and f["last_atg_to_cds"] == 50, f
    assert f["longest_homopolymer"] == 49, f
    assert abs(f["frac_C"] - 0.98) < 1e-6 and abs(f["gc_fraction"] - 1.0) < 1e-6, f

    # One uAUG at index 0 that hits TAA at codon 2 -> a closed uORF of 9 nt.
    seq = "ATG" + "CCC" + "TAA" + "A" * 41
    f = dict(zip(FEATURE_NAMES, features_one(seq)))
    assert len(seq) == 50
    assert f["n_atg"] == 1 and f["n_uorf"] == 1 and f["n_uaug_no_stop"] == 0, f
    assert f["longest_uorf_nt"] == 9, f
    assert f["first_atg_from_cap"] == 0 and f["last_atg_to_cds"] == 50, f
    # (50 - 0) % 3 == 2, so this uAUG is out of frame with the CDS.
    assert f["n_atg_in_frame"] == 0 and f["n_atg_out_of_frame"] == 1, f

    # An in-frame uAUG with no stop before the CDS: index 2 gives (50-2) % 3 == 0.
    seq = "CC" + "ATG" + "CCC" * 15
    assert len(seq) == 50
    f = dict(zip(FEATURE_NAMES, features_one(seq)))
    assert f["n_atg_in_frame"] == 1 and f["n_uorf"] == 0 and f["n_uaug_no_stop"] == 1, f

    # Kozak: a perfect gccAcc context before the main AUG scores 6.
    seq = "A" * 44 + "GCCACC"
    f = dict(zip(FEATURE_NAMES, features_one(seq)))
    assert f["kozak_main"] == 6, f
    seq = "A" * 44 + "TTTTTT"
    f = dict(zip(FEATURE_NAMES, features_one(seq)))
    assert f["kozak_main"] == 0, f

    # Structure: a hairpin folds, a poly-A does not.
    hp = dict(zip(FEATURE_NAMES, features_one("GGGGGGGGGGAAAAAACCCCCCCCCC" + "A" * 24)))
    flat = dict(zip(FEATURE_NAMES, features_one("A" * 50)))
    assert hp["mfe_full"] < -5 and flat["mfe_full"] == 0.0, (hp["mfe_full"], flat["mfe_full"])

    assert len(FEATURE_NAMES) == 38 == len(features_one("A" * 50))
    print("selftest OK: 38 features, all hand-checked cases pass")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--column", default="utr")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--timing", type=int, default=0)
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return 0

    if args.timing:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        df = pd.read_parquet(os.path.join(root, "data", "processed", "random.parquet"),
                             columns=["utr"])
        seqs = df["utr"].head(args.timing).tolist()
        t0 = time.time()
        compute(seqs, 1)
        dt = time.time() - t0
        print("%d sequences, 1 worker: %.1f s  (%.2f ms each)" % (args.timing, dt, 1000 * dt / len(seqs)))
        print("estimate for 280,000 sequences: %.1f min single-threaded" % (dt / len(seqs) * 280_000 / 60))
        return 0

    if not args.input or not args.output:
        raise SystemExit("--input and --output are required")

    df = pd.read_parquet(args.input, columns=[args.column])
    seqs = df[args.column].tolist()
    print("computing 38 features for %d sequences with %d workers" % (len(seqs), args.workers), flush=True)
    t0 = time.time()
    X = compute(seqs, args.workers)
    dt = time.time() - t0
    print("done in %.0f s (%.2f ms per sequence)" % (dt, 1000 * dt / len(seqs)))
    out = pd.DataFrame(X, columns=FEATURE_NAMES)
    out.to_parquet(args.output, index=False)
    print("wrote", args.output, out.shape)
    return 0


if __name__ == "__main__":
    sys.exit(main())
