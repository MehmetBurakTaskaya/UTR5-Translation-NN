"""A5: the one evaluation. Reads the test rows for the first and only time.

Everything the analysis plan asks for is measured here, in a single run, and written to
results/final_metrics.json with a timestamp:

  random held-out, top 20,000 by read count  -- the primary number (M3, M4)
  the 46,033-row low-read tail               -- never trained on (M3)
  natural human + SNV, top 25,000 by reads   -- comparable to the paper's 0.811 (M8a)
  natural human + SNV, all 50,600 rows       -- no read filter (M8b)
  variable-length human UTRs, by length bin  -- the real length question (M8c)
  variant vs wild-type log2 change           -- paired on `mother` (M9, addendum 1)

Both models are evaluated on every set: the ridge baseline from A3 and the three CNN
seeds, whose reported number is their mean with the spread beside it.

Run from the project root, once:  python scripts/08_evaluate.py --lr 1e-3
"""

import argparse
import json
import os
import sys
import time

# torch before pandas, or its DLL load fails on Windows (WinError 1114).
import torch

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

_feat = import_module("05_features")
_train = import_module("07_train_cnn")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(RESULTS, "models")

SEEDS = _train.SEEDS
LENGTH_BINS = [(50, 59), (60, 74), (75, 100)]


def metrics(y, pred):
    return {
        "pearson_r2": round(float(stats.linregress(y, pred).rvalue ** 2), 4),
        "r2_score": round(float(r2_score(y, pred)), 4),
        "spearman_rho": round(float(stats.spearmanr(y, pred).statistic), 4),
        "n": int(len(y)),
    }


class Baseline:
    def __init__(self):
        z = np.load(os.path.join(RESULTS, "baseline_model.npz"), allow_pickle=True)
        self.coef, self.intercept = z["coef"], z["intercept"]
        self.x_mean, self.x_scale = z["x_mean"], z["x_scale"]
        self.y_mean, self.y_sd = float(z["y_mean"]), float(z["y_sd"])
        self.alpha = float(z["alpha"])
        assert list(z["feature_names"]) == list(_feat.FEATURE_NAMES)

    def predict(self, X):
        Xs = (np.asarray(X, dtype=np.float64) - self.x_mean) / self.x_scale
        return (Xs @ self.coef + self.intercept) * self.y_sd + self.y_mean


class CNNEnsemble:
    """The three seeds, each predicting in MRL units via the training-set scaler."""

    def __init__(self, lr, y_mean, y_sd):
        self.models, self.seeds = [], []
        for seed in SEEDS:
            path = os.path.join(MODELS, "cnn_seed%d_lr%g.pt" % (seed, lr))
            if not os.path.exists(path):
                raise SystemExit("missing checkpoint: %s" % path)
            m = _train.Optimus()
            m.load_state_dict(torch.load(path, weights_only=True))
            m.eval()
            self.models.append(m)
            self.seeds.append(seed)
        self.y_mean, self.y_sd = y_mean, y_sd

    def predict_each(self, seqs):
        X = torch.from_numpy(_train.one_hot_uint8(seqs))
        out = []
        for m in self.models:
            preds = []
            with torch.no_grad():
                for i in range(0, len(X), 1024):
                    preds.append(m(X[i:i + 1024].float()).numpy())
            out.append(np.concatenate(preds) * self.y_sd + self.y_mean)
        return out


def summarise_seeds(y, preds_per_seed, seeds):
    per = [metrics(y, p) for p in preds_per_seed]
    keys = ("pearson_r2", "r2_score", "spearman_rho")
    return {
        "per_seed": {str(s): m for s, m in zip(seeds, per)},
        "mean": {k: round(float(np.mean([m[k] for m in per])), 4) for k in keys},
        "sd": {k: round(float(np.std([m[k] for m in per])), 4) for k in keys},
        "n": per[0]["n"],
    }


def evaluate_set(name, seqs, y, features, baseline, cnn, out):
    print("  %-28s n=%d" % (name, len(seqs)), flush=True)
    block = {"baseline": metrics(y, baseline.predict(features))}
    block["cnn"] = summarise_seeds(y, cnn.predict_each(seqs), cnn.seeds)
    out[name] = block
    print("      baseline r2=%.4f   cnn mean r2=%.4f (sd %.4f)"
          % (block["baseline"]["pearson_r2"], block["cnn"]["mean"]["pearson_r2"],
             block["cnn"]["sd"]["pearson_r2"]), flush=True)


def log2_ratio(pred_var, pred_wt, floor=0.01):
    """log2 of a predicted ratio, guarded. A regression can in principle predict a
    non-positive MRL, which has no logarithm; the guard is counted, never hidden."""
    a = np.asarray(pred_var, dtype=np.float64)
    b = np.asarray(pred_wt, dtype=np.float64)
    n_clipped = int((a < floor).sum() + (b < floor).sum())
    return np.log2(np.maximum(a, floor) / np.maximum(b, floor)), n_clipped


def variant_block(nat, baseline, cnn, out):
    """M9 + addendum 1: pair each variant to the normal row sharing its `mother`."""
    d = nat[nat["designed"] == True]                                    # noqa: E712
    norm = d[d["info4"] == "normal"][["mother", "utr", "rl", "info1", "info3"]]
    var = d[d["info4"] == "variant"][["mother", "utr", "rl", "info1", "info3"]]
    pairs = var.merge(norm, on="mother", suffixes=("_var", "_wt"))
    print("  variant pairs: %d (info1 agrees in %d)"
          % (len(pairs), int((pairs["info1_var"] == pairs["info1_wt"]).sum())), flush=True)

    feats_var = _feat.compute(pairs["utr_var"].tolist(), workers=4)
    feats_wt = _feat.compute(pairs["utr_wt"].tolist(), workers=4)
    obs = np.log2(pairs["rl_var"].to_numpy() / pairs["rl_wt"].to_numpy())

    block = {
        "n_pairs": int(len(pairs)),
        "n_info1_agrees": int((pairs["info1_var"] == pairs["info1_wt"]).sum()),
        "n_single_nucleotide": int(sum(
            sum(a != b for a, b in zip(v, w)) == 1
            for v, w in zip(pairs["utr_var"], pairs["utr_wt"]))),
        "paper_reports_n_pairs": 1597,
    }
    one_nt = np.asarray([sum(a != b for a, b in zip(v, w)) == 1
                         for v, w in zip(pairs["utr_var"], pairs["utr_wt"])])
    big = np.abs(obs) > 0.5

    pred_b, clipped_b = log2_ratio(baseline.predict(feats_var), baseline.predict(feats_wt))
    preds_var = cnn.predict_each(pairs["utr_var"].tolist())
    preds_wt = cnn.predict_each(pairs["utr_wt"].tolist())
    pairs_cnn = [log2_ratio(a, b) for a, b in zip(preds_var, preds_wt)]
    preds_cnn = [p for p, _ in pairs_cnn]
    block["n_predictions_clipped_at_0.01"] = {
        "baseline": clipped_b, "cnn_per_seed": [c for _, c in pairs_cnn],
    }

    for label, mask in (("all_pairs", np.ones(len(obs), bool)),
                        ("single_nucleotide_only", one_nt),
                        ("abs_log2_change_over_0.5", big)):
        if mask.sum() < 10:
            continue
        block[label] = {
            "baseline": metrics(obs[mask], pred_b[mask]),
            "cnn": summarise_seeds(obs[mask], [p[mask] for p in preds_cnn], cnn.seeds),
        }
        print("      %-26s n=%-5d baseline r2=%.4f  cnn mean r2=%.4f"
              % (label, int(mask.sum()), block[label]["baseline"]["pearson_r2"],
                 block[label]["cnn"]["mean"]["pearson_r2"]), flush=True)
    block["paper_all_pairs_r2"] = 0.555
    block["paper_large_change_r2"] = 0.76
    out["variant_log2_change"] = block


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, required=True, help="the rate chosen on validation")
    args = ap.parse_args()

    t0 = time.time()
    baseline = Baseline()
    rnd = pd.read_parquet(os.path.join(PROC, "random.parquet"))
    X_rnd = pd.read_parquet(os.path.join(PROC, "features_random.parquet")).to_numpy(np.float64)
    train_rl = rnd.loc[rnd["split"] == "train", "rl"].to_numpy(np.float64)
    y_mean, y_sd = float(train_rl.mean()), float(train_rl.std())
    cnn = CNNEnsemble(args.lr, y_mean, y_sd)

    out = {
        "stage": "A5 evaluation -- the single test measurement",
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "chosen_lr": args.lr,
        "seeds": SEEDS,
        "baseline_alpha": baseline.alpha,
        "target_scaler": {"mean": y_mean, "sd": y_sd, "fit_on": "train"},
        "reference": {
            "paper_random_heldout_pearson_r2": 0.9339,
            "paper_natural_top25k_pearson_r2": 0.811,
            "paper_kmer_linear_model": 0.66,
            "pass_mark": 0.90,
        },
    }

    print("random library:")
    for split in ("test", "tail"):
        m = rnd["split"] == split
        evaluate_set("random_" + split, rnd.loc[m, "utr"].tolist(),
                     rnd.loc[m, "rl"].to_numpy(np.float64), X_rnd[m.to_numpy()],
                     baseline, cnn, out)

    print("natural UTRs:")
    nat = pd.read_parquet(os.path.join(PROC, "natural.parquet"))
    X_nat = _feat.compute(nat["utr"].tolist(), workers=4)
    top = nat["top25k"].to_numpy()
    evaluate_set("natural_top25k", nat.loc[top, "utr"].tolist(),
                 nat.loc[top, "rl"].to_numpy(np.float64), X_nat[top], baseline, cnn, out)
    evaluate_set("natural_all", nat["utr"].tolist(),
                 nat["rl"].to_numpy(np.float64), X_nat, baseline, cnn, out)
    variant_block(nat, baseline, cnn, out)

    print("variable-length human UTRs (last 50 nt):")
    var = pd.read_parquet(os.path.join(PROC, "varlen.parquet"))
    usable = var[var["usable"]].reset_index(drop=True)
    out["varlen_rows_shorter_than_50_excluded"] = int((~var["usable"]).sum())
    X_var = _feat.compute(usable["utr50"].tolist(), workers=4)
    evaluate_set("varlen_human_all", usable["utr50"].tolist(),
                 usable["rl"].to_numpy(np.float64), X_var, baseline, cnn, out)
    for lo, hi in LENGTH_BINS:
        m = ((usable["len"] >= lo) & (usable["len"] <= hi)).to_numpy()
        evaluate_set("varlen_human_%d_%d" % (lo, hi), usable.loc[m, "utr50"].tolist(),
                     usable.loc[m, "rl"].to_numpy(np.float64), X_var[m], baseline, cnn, out)

    out["seconds"] = round(time.time() - t0, 1)
    path = os.path.join(RESULTS, "final_metrics.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("\nwrote", path, "in %.0f s" % out["seconds"])

    primary = out["random_test"]
    print("\nPRIMARY (random held-out, n=20,000):")
    print("  baseline        Pearson r2 = %.4f" % primary["baseline"]["pearson_r2"])
    print("  this project    Pearson r2 = %.4f  (sd %.4f over %d seeds)"
          % (primary["cnn"]["mean"]["pearson_r2"], primary["cnn"]["sd"]["pearson_r2"], len(SEEDS)))
    print("  published       Pearson r2 = 0.9339")
    verdict = ("reproduced" if primary["cnn"]["mean"]["pearson_r2"] >= 0.90
               else "close, not there" if primary["cnn"]["mean"]["pearson_r2"] >= 0.85
               else "not reproduced")
    print("  verdict by M5:", verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
