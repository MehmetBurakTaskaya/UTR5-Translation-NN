"""The single command. Rebuilds every table and figure from the stored outputs.

    python run_all.py                 tables and figures from what is already in results/
    python run_all.py --from-scratch  everything, including the download and training

By default nothing heavy runs: the fitted models in results/models/ and the measured
metrics in results/final_metrics.json are taken as given, and the tables and figures are
rebuilt from them. That is what makes the repository checkable by someone who does not
want to spend an hour of CPU.

--from-scratch runs the whole chain in order: download (431 MB), the data dictionary's
checks, the dataset tables, the 38 features, the ridge baseline, the learning-rate
selection, three seeds of the CNN, the single evaluation, the figures and the tables.
Expect roughly an hour on a laptop CPU.
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CHOSEN_LR = "1e-3"   # chosen on validation; see results/cnn_lr_selection.json

LIGHT = [
    ("figures from the stored models", ["scripts/09_figures.py", "--lr", CHOSEN_LR]),
    ("exploratory error analysis", ["scripts/12_error_analysis.py", "--lr", CHOSEN_LR]),
    ("tables from the stored metrics", ["scripts/10_tables.py"]),
]
# scripts/11_make_notebook.py is deliberately not in this list: it writes an *unexecuted*
# notebook, and the one in the repository is executed with its outputs. Rebuild it by hand
# when its narrative changes, then run it once.

HEAVY = [
    ("download GSE114002 (431 MB)", ["scripts/01_download_data.py"]),
    ("inspect every column", ["scripts/02_inspect_data.py"]),
    ("verify the table structure", ["scripts/03_verify_structure.py"]),
    ("build the analysis tables", ["scripts/04_build_dataset.py"]),
    ("feature self-test", ["scripts/05_features.py", "--selftest"]),
    ("features for the random library", ["scripts/05_features.py",
                                         "--input", "data/processed/random.parquet",
                                         "--column", "utr",
                                         "--output", "data/processed/features_random.parquet",
                                         "--workers", "4"]),
    ("ridge baseline", ["scripts/06_baseline.py"]),
    ("learning-rate selection", ["scripts/07_train_cnn.py", "--select-lr"]),
    ("train seeds 1338 and 1339", ["scripts/07_train_cnn.py", "--train",
                                   "--lr", CHOSEN_LR, "--seeds", "1338", "1339"]),
    ("the single evaluation", ["scripts/08_evaluate.py", "--lr", CHOSEN_LR]),
]


def run(label, args):
    print("\n=== %s" % label, flush=True)
    t0 = time.time()
    proc = subprocess.run([PY] + args, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit("FAILED (%s): exit %d" % (label, proc.returncode))
    print("--- %s: %.0f s" % (label, time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-scratch", action="store_true",
                    help="also download the data and retrain (about an hour)")
    args = ap.parse_args()

    steps = (HEAVY + LIGHT) if args.from_scratch else LIGHT
    if not args.from_scratch:
        needed = os.path.join(ROOT, "results", "final_metrics.json")
        if not os.path.exists(needed):
            raise SystemExit("missing %s -- run with --from-scratch first" % needed)
    t0 = time.time()
    for label, step in steps:
        run(label, step)
    print("\nall done in %.1f min" % ((time.time() - t0) / 60))
    return 0


if __name__ == "__main__":
    sys.exit(main())
