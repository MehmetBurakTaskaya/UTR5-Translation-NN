"""A7, exploratory: what do the natural UTRs the model gets most wrong have in common?

Designed after the main result was known and labelled exploratory throughout. It changes
no rule, retrains nothing and has no bearing on the primary number. The plan -- what counts
as "worst", which variables are compared, and what counts as a finding -- was written into
the README before this script ran.

A finding needs q < 0.01 (Benjamini-Hochberg) AND |Cohen's d| >= 0.3, and must survive in
at least 3 of the 5 read-depth quintiles, because the boring explanation -- the model looks
wrong where the label is noisy -- has to be ruled out first.

Run from the project root:  python scripts/12_error_analysis.py --lr 1e-3
"""

import argparse
import json
import os
import re
import sys
import time

# torch before pandas, or its DLL load fails on Windows (WinError 1114).
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

_feat = import_module("05_features")
_train = import_module("07_train_cnn")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(RESULTS, "models")
FIGURES = os.path.join(ROOT, "figures")

WORST_FRACTION = 0.05          # top 5% by |residual|
Q_THRESHOLD = 0.01
D_THRESHOLD = 0.3
N_QUINTILES = 5
MIN_QUINTILES = 3
G4 = re.compile(r"G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}")

plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 200, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})


def predict_mean(seqs, lr, y_mean, y_sd):
    X = torch.from_numpy(_train.one_hot_uint8(seqs))
    total = np.zeros(len(seqs))
    for seed in _train.SEEDS:
        m = _train.Optimus()
        m.load_state_dict(torch.load(
            os.path.join(MODELS, "cnn_seed%d_lr%g.pt" % (seed, lr)), weights_only=True))
        m.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), 2048):
                preds.append(m(X[i:i + 2048].float()).numpy())
        total += np.concatenate(preds)
    return total / len(_train.SEEDS) * y_sd + y_mean


def cohens_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return 0.0 if pooled == 0 else float((np.mean(a) - np.mean(b)) / pooled)


def compare(table, mask, columns):
    """Worst group (mask) against the rest, one row per variable."""
    rows = []
    for col in columns:
        a = table.loc[mask, col].to_numpy(dtype=float)
        b = table.loc[~mask, col].to_numpy(dtype=float)
        if np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]:
            continue
        try:
            p = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
        except ValueError:
            continue
        rows.append({"variable": col, "mean_worst": float(np.mean(a)),
                     "mean_rest": float(np.mean(b)), "cohens_d": cohens_d(a, b), "p": p})
    df = pd.DataFrame(rows)
    df["q"] = stats.false_discovery_control(df["p"].to_numpy(), method="bh")
    df["finding"] = (df["q"] < Q_THRESHOLD) & (df["cohens_d"].abs() >= D_THRESHOLD)
    return df.sort_values("cohens_d", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def quintile_check(table, residual_abs, columns, depth_col="total"):
    """Repeat the comparison inside read-depth quintiles."""
    quint = pd.qcut(table[depth_col], N_QUINTILES, labels=False, duplicates="drop")
    survives = {c: 0 for c in columns}
    per_quintile = {}
    for q in sorted(pd.unique(quint.dropna())):
        sub = table[quint == q]
        if len(sub) < 200:
            continue
        cut = np.quantile(residual_abs[quint == q], 1 - WORST_FRACTION)
        mask = pd.Series(residual_abs[quint == q] >= cut, index=sub.index)
        res = compare(sub, mask, columns)
        per_quintile[int(q)] = {
            "n": int(len(sub)),
            "depth_range": [float(sub[depth_col].min()), float(sub[depth_col].max())],
            "findings": res.loc[res["finding"], "variable"].tolist(),
        }
        for v in per_quintile[int(q)]["findings"]:
            survives[v] += 1
    return survives, per_quintile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, required=True)
    args = ap.parse_args()
    t0 = time.time()

    rnd = pd.read_parquet(os.path.join(PROC, "random.parquet"), columns=["rl", "split"])
    train_rl = rnd.loc[rnd["split"] == "train", "rl"].to_numpy(np.float64)
    y_mean, y_sd = float(train_rl.mean()), float(train_rl.std())

    nat = pd.read_parquet(os.path.join(PROC, "natural.parquet")).reset_index(drop=True)
    print("natural rows:", len(nat), flush=True)
    pred = predict_mean(nat["utr"].tolist(), args.lr, y_mean, y_sd)
    obs = nat["rl"].to_numpy(np.float64)
    residual = obs - pred

    feats = pd.DataFrame(_feat.compute(nat["utr"].tolist(), workers=4),
                         columns=_feat.FEATURE_NAMES)
    table = feats.copy()
    table["observed_mrl"] = obs
    table["predicted_mrl"] = pred
    table["read_depth"] = nat["total"].to_numpy(float)
    table["total"] = nat["total"].to_numpy(float)
    table["is_snv_library"] = (nat["library"] == "snv").astype(float).to_numpy()
    table["is_designed_exact"] = nat["designed"].astype(float).to_numpy()
    table["has_g_quadruplex"] = np.asarray(
        [1.0 if G4.search(s) else 0.0 for s in nat["utr"]], dtype=float)
    table["pyrimidine_fraction"] = np.asarray(
        [(s.count("C") + s.count("T")) / len(s) for s in nat["utr"]], dtype=float)

    columns = [c for c in table.columns if c != "predicted_mrl"]
    out = {
        "stage": "A7 exploratory error analysis",
        "label": "EXPLORATORY -- designed after the main result; changes nothing upstream",
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "n_rows": int(len(nat)),
        "worst_fraction": WORST_FRACTION,
        "thresholds": {"q": Q_THRESHOLD, "abs_cohens_d": D_THRESHOLD,
                       "min_quintiles": MIN_QUINTILES, "n_quintiles": N_QUINTILES},
        "residual": {"mean": float(residual.mean()), "sd": float(residual.std()),
                     "abs_mean": float(np.abs(residual).mean())},
    }

    abs_res = np.abs(residual)
    cut = float(np.quantile(abs_res, 1 - WORST_FRACTION))
    worst = pd.Series(abs_res >= cut, index=table.index)
    out["worst_group"] = {"abs_residual_cut": round(cut, 4), "n": int(worst.sum())}
    print("worst %d rows, |residual| >= %.3f" % (worst.sum(), cut), flush=True)

    overall = compare(table, worst, columns)
    out["overall"] = overall.round(5).to_dict("records")
    print("\nlargest effects, worst 5% vs the rest:")
    print(overall.head(10).to_string(index=False), flush=True)

    survives, per_quintile = quintile_check(table, abs_res, columns)
    out["quintile_survival"] = {k: v for k, v in sorted(survives.items(), key=lambda kv: -kv[1]) if v}
    out["per_quintile"] = per_quintile

    confirmed = [r["variable"] for r in out["overall"]
                 if r["finding"] and survives.get(r["variable"], 0) >= MIN_QUINTILES]
    out["confirmed_findings"] = confirmed
    out["findings_overall_only"] = [r["variable"] for r in out["overall"]
                                    if r["finding"] and r["variable"] not in confirmed]
    print("\nconfirmed (passes thresholds and survives >= %d of %d depth quintiles): %s"
          % (MIN_QUINTILES, N_QUINTILES, confirmed or "NONE"), flush=True)
    print("passed overall but not depth-robust:", out["findings_overall_only"] or "none", flush=True)

    # The two directions, each the outer 2.5%.
    for label, sel in (("model_predicted_too_high", residual <= np.quantile(residual, 0.025)),
                       ("model_predicted_too_low", residual >= np.quantile(residual, 0.975))):
        res = compare(table, pd.Series(sel, index=table.index), columns)
        out[label] = res.head(12).round(5).to_dict("records")
        top = res[res["finding"]].head(5)["variable"].tolist()
        print("%s -> %s" % (label, top or "no variable passes both thresholds"), flush=True)

    # Sensitivity: the paper's top-25,000 subset.
    top25 = nat["top25k"].to_numpy()
    sub = table[top25].reset_index(drop=True)
    sub_res = np.abs(residual[top25])
    sub_cut = float(np.quantile(sub_res, 1 - WORST_FRACTION))
    sub_cmp = compare(sub, pd.Series(sub_res >= sub_cut, index=sub.index), columns)
    out["sensitivity_top25k"] = {
        "n": int(top25.sum()),
        "findings": sub_cmp.loc[sub_cmp["finding"], "variable"].tolist(),
        "top": sub_cmp.head(8).round(5).to_dict("records"),
    }

    # Is the worst group simply outside what training ever showed the model? Each mean is
    # placed as a percentile of the training split's own distribution.
    train_mask = (rnd["split"] == "train").to_numpy()
    X_train = pd.read_parquet(os.path.join(PROC, "features_random.parquet"))[train_mask]
    too_high = residual <= np.quantile(residual, 0.025)
    too_low = residual >= np.quantile(residual, 0.975)
    percentiles = {}
    for col in ["frac_G", "frac_GG", "frac_C", "frac_CC", "gc_fraction", "mfe_full",
                "has_poly_u6"]:
        tr = X_train[col].to_numpy(float)
        percentiles[col] = {
            "train_mean": round(float(tr.mean()), 4),
            "train_sd": round(float(tr.std()), 4),
            "worst_mean_percentile_in_train": round(float((tr <= table.loc[worst, col].mean()).mean() * 100), 3),
            "too_high_group_percentile": round(float((tr <= table.loc[too_high, col].mean()).mean() * 100), 3),
            "too_low_group_percentile": round(float((tr <= table.loc[too_low, col].mean()).mean() * 100), 3),
        }
    out["training_distribution_percentiles"] = percentiles
    out["systematic_bias"] = {
        "mean_residual_natural": round(float(residual.mean()), 4),
        "train_mrl_mean": round(y_mean, 4),
        "natural_mrl_mean": round(float(obs.mean()), 4),
        "difference_of_means": round(float(y_mean - obs.mean()), 4),
        "note": "the mean residual and the difference of library means are nearly the same "
                "number: the model carries its training set's centre",
    }

    out["not_done"] = [
        "gene family: no gene symbols in this table, only chromosome coordinates; "
        "no annotation was downloaded, so the line is left empty rather than guessed",
        "known RBP motifs: no motif database available locally; only the G-quadruplex "
        "regex was testable",
        "the 5' TOP motif cannot appear in this window: these 50 nt are the CDS-proximal "
        "end of the UTR, not the cap end",
    ]

    figure(table, residual, worst, overall)
    out["seconds"] = round(time.time() - t0, 1)
    path = os.path.join(RESULTS, "a7_error_analysis.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("\nwrote", path, "in %.0f s" % out["seconds"])
    return 0


def figure(table, residual, worst, overall):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))

    ax = axes[0]
    depth = table["read_depth"].to_numpy()
    ax.scatter(depth, np.abs(residual), s=2, alpha=0.08, color="#1b6ca8", rasterized=True)
    quint = pd.qcut(table["read_depth"], N_QUINTILES, labels=False, duplicates="drop")
    centres, means = [], []
    for q in sorted(pd.unique(quint.dropna())):
        m = quint == q
        centres.append(float(np.median(depth[m])))
        means.append(float(np.mean(np.abs(residual)[m])))
    ax.plot(centres, means, color="#c0392b", marker="o", lw=1.6, label="mean per depth quintile")
    ax.set_xscale("log")
    ax.set_xlabel("read depth")
    ax.set_ylabel("|observed - predicted| MRL")
    ax.set_title("Error against label noise")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.scatter(table["predicted_mrl"], residual, s=2, alpha=0.08, color="#555555", rasterized=True)
    ax.axhline(0, color="#c0392b", lw=1)
    ax.set_xlabel("predicted MRL")
    ax.set_ylabel("residual (observed - predicted)")
    ax.set_title("Where the model sits wrong")

    ax = axes[2]
    top = overall.head(8).iloc[::-1]
    colors = ["#c0392b" if v < 0 else "#1b6ca8" for v in top["cohens_d"]]
    ax.barh(top["variable"], top["cohens_d"], color=colors)
    ax.axvline(0, color="#999999", lw=0.8)
    for x in (-D_THRESHOLD, D_THRESHOLD):
        ax.axvline(x, color="#999999", lw=0.8, ls="--")
    ax.set_xlabel("Cohen's d, worst 5% vs the rest\n(dashed: the 0.3 threshold set in advance)")
    ax.set_title("What separates the worst errors")

    fig.suptitle("A7, exploratory: natural UTRs the model gets most wrong", y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        # The PDF's creation date is dropped so reruns are byte-identical.
        extra = {"metadata": {"CreationDate": None}} if ext == "pdf" else {}
        fig.savefig(os.path.join(FIGURES, "fig6_a7_error_analysis." + ext),
                    bbox_inches="tight", **extra)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
