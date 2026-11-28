"""A6: the four interpretation figures the frozen rule pre-specified (M10), plus the baseline's coefficients.

Each figure answers a question translation biology already has an answer to, so the point
is whether the model agrees. M10 wrote the expectations down before any of this ran:

  fig1  ATG inserted at every position, split by frame
        expected: out-of-frame costs more than in-frame; the effect weakens very close
        to the cap
  fig2  the main start codon's Kozak context, base by base at positions -1..-6
        expected: MRL rises with the context score, and a purine at -3 matters most
  fig3  in silico saturation mutagenesis of CPOX, TMEM127 and RPL5
        expected: the largest effects are changes that create or destroy an ATG
  fig4  saliency by position
        expected: the last ~10 nt before the CDS carry the most weight

Run after A5:  python scripts/09_figures.py --lr 1e-3
"""

import argparse
import json
import os
import sys
import time

# torch before pandas, or its DLL load fails on Windows (WinError 1114).
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

_train = import_module("07_train_cnn")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(RESULTS, "models")
FIGURES = os.path.join(ROOT, "figures")

UTR_LEN = 50
BASES = "ACGT"
N_SCAN = 2000          # sequences used for the scanning figures
SEED = 1337
GENES = {"CPOX": "rs867711777", "TMEM127": "rs121908813", "RPL5": "rs376208311"}

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 200, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.labelsize": 9, "legend.frameon": False,
})
COLORS = {"in": "#1b6ca8", "out1": "#c0392b", "out2": "#e67e22", "flat": "#555555"}


def save(fig, name, **kw):
    """PNG plus PDF. The PDF's creation date is dropped so reruns are byte-identical."""
    for ext in ("png", "pdf"):
        extra = {"metadata": {"CreationDate": None}} if ext == "pdf" else {}
        fig.savefig(os.path.join(FIGURES, name + "." + ext), **extra, **kw)


class Model:
    """The three seeds averaged -- the same object the reported numbers come from."""

    def __init__(self, lr, y_mean, y_sd):
        self.models = []
        for seed in _train.SEEDS:
            m = _train.Optimus()
            m.load_state_dict(torch.load(
                os.path.join(MODELS, "cnn_seed%d_lr%g.pt" % (seed, lr)), weights_only=True))
            m.eval()
            self.models.append(m)
        self.y_mean, self.y_sd = y_mean, y_sd

    def predict(self, seqs, batch=2048):
        X = torch.from_numpy(_train.one_hot_uint8(seqs))
        total = np.zeros(len(seqs), dtype=np.float64)
        for m in self.models:
            preds = []
            with torch.no_grad():
                for i in range(0, len(X), batch):
                    preds.append(m(X[i:i + batch].float()).numpy())
            total += np.concatenate(preds)
        return total / len(self.models) * self.y_sd + self.y_mean

    def saliency(self, seqs, batch=256):
        """Mean |d prediction / d input| per position, over the given sequences."""
        X = torch.from_numpy(_train.one_hot_uint8(seqs)).float()
        acc = np.zeros(UTR_LEN)
        for i in range(0, len(X), batch):
            xb = X[i:i + batch].clone().requires_grad_(True)
            out = sum(m(xb).sum() for m in self.models) / len(self.models)
            out.backward()
            acc += xb.grad.abs().sum(dim=1).sum(dim=0).numpy()
        return acc / len(seqs) * self.y_sd


def fig1_atg_scan(model, seqs, notes):
    base = model.predict(seqs)
    positions = list(range(UTR_LEN - 2))
    by_frame = {0: [], 1: [], 2: []}
    for pos in positions:
        mutated = [s[:pos] + "ATG" + s[pos + 3:] for s in seqs]
        delta = float(np.mean(model.predict(mutated) - base))
        by_frame[(UTR_LEN - pos) % 3].append((pos, delta))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    labels = {0: "in frame with the CDS", 1: "out of frame (+1)", 2: "out of frame (+2)"}
    keys = {0: "in", 1: "out1", 2: "out2"}
    for frame, pts in by_frame.items():
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", ms=2.5, lw=1.2, color=COLORS[keys[frame]], label=labels[frame])
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("position of the inserted ATG (nt from the cap)")
    ax.set_ylabel("change in predicted MRL")
    ax.set_title("An ATG inserted at every position, by reading frame (n = %d sequences)" % len(seqs))
    ax.legend(loc="center right")
    fig.tight_layout()
    save(fig, "fig1_atg_scan")
    plt.close(fig)

    means = {labels[f]: round(float(np.mean([d for _, d in pts])), 4) for f, pts in by_frame.items()}
    cap_zone = {labels[f]: round(float(np.mean([d for p, d in pts if p < 6])), 4)
                for f, pts in by_frame.items()}
    notes["fig1_atg_scan"] = {
        "mean_delta_mrl_by_frame": means,
        "mean_delta_mrl_first_6_nt": cap_zone,
        "expectation": "out-of-frame worse than in-frame; the effect weakens near the cap",
        "per_position": {labels[f]: [[p, round(d, 4)] for p, d in pts]
                         for f, pts in by_frame.items()},
    }
    print("  fig1", means, flush=True)


def fig2_kozak(model, seqs, notes):
    base = model.predict(seqs)
    rows = []
    for offset in range(1, 7):                      # position -1 .. -6
        pos = UTR_LEN - offset
        for b in BASES:
            mutated = [s[:pos] + b + s[pos + 1:] for s in seqs]
            rows.append({"position": -offset, "base": b,
                         "delta": float(np.mean(model.predict(mutated) - base))})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    width = 0.2
    xs = np.arange(6)
    for k, b in enumerate(BASES):
        sub = df[df["base"] == b].sort_values("position", ascending=False)
        ax.bar(xs + (k - 1.5) * width, sub["delta"].to_numpy(), width,
               label=b, color=["#2e7d32", "#1565c0", "#ef6c00", "#6a1b9a"][k])
    ax.set_xticks(xs)
    ax.set_xticklabels(["-6", "-5", "-4", "-3", "-2", "-1"])
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("position before the main AUG")
    ax.set_ylabel("change in predicted MRL")
    ax.set_title("The main start codon's context, one base at a time (n = %d)" % len(seqs))
    ax.legend(ncol=4, loc="upper left")
    fig.tight_layout()
    save(fig, "fig2_kozak_context")
    plt.close(fig)

    minus3 = df[df["position"] == -3].set_index("base")["delta"]
    notes["fig2_kozak_context"] = {
        "delta_by_position_and_base": df.round(4).to_dict("records"),
        "purine_advantage_at_minus3": round(float(
            (minus3["A"] + minus3["G"]) / 2 - (minus3["C"] + minus3["T"]) / 2), 4),
        "largest_absolute_effect_position": int(
            df.assign(a=df["delta"].abs()).sort_values("a", ascending=False)["position"].iloc[0]),
        "expectation": "a purine at -3 helps most; a strong context raises MRL",
    }
    print("  fig2 purine advantage at -3:",
          notes["fig2_kozak_context"]["purine_advantage_at_minus3"], flush=True)


def fig3_mutagenesis(model, notes):
    nat = pd.read_parquet(os.path.join(PROC, "natural.parquet"))
    panels = []
    for gene, rs in GENES.items():
        hit = nat[nat["info1"] == rs]
        if hit.empty:
            continue
        wt = hit.iloc[0]["mother"]
        variant_rows = hit[hit["info4"] == "variant"]
        changed = []
        for _, r in variant_rows.iterrows():
            diffs = [i for i, (a, b) in enumerate(zip(r["utr"], wt)) if a != b]
            if len(diffs) == 1:
                changed.append((diffs[0], r["utr"][diffs[0]]))
        panels.append((gene, wt, changed))

    if not panels:
        print("  fig3 skipped: none of the three genes found")
        return

    base_pred = model.predict([wt for _, wt, _ in panels])
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.1 * len(panels)), squeeze=False)
    summary = {}
    for k, (gene, wt, changed) in enumerate(panels):
        grid = np.full((4, UTR_LEN), np.nan)
        muts, coords = [], []
        for pos in range(UTR_LEN):
            for bi, b in enumerate(BASES):
                if b == wt[pos]:
                    continue
                muts.append(wt[:pos] + b + wt[pos + 1:])
                coords.append((bi, pos))
        preds = model.predict(muts)
        for (bi, pos), p in zip(coords, preds):
            grid[bi, pos] = p - base_pred[k]

        ax = axes[k][0]
        vmax = float(np.nanmax(np.abs(grid)))
        im = ax.imshow(grid, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_yticks(range(4))
        ax.set_yticklabels(list(BASES))
        ax.set_xticks(range(0, UTR_LEN, 5))
        ax.set_title("%s -- predicted change in MRL for every single-nucleotide change" % gene)
        ax.set_ylabel("new base")
        for pos, newbase in changed:
            ax.add_patch(plt.Rectangle((pos - 0.5, BASES.index(newbase) - 0.5), 1, 1,
                                       fill=False, edgecolor="black", lw=1.6))
        fig.colorbar(im, ax=ax, pad=0.01, label="dMRL")

        creates = []
        destroys = []
        for pos in range(UTR_LEN):
            for bi, b in enumerate(BASES):
                if np.isnan(grid[bi, pos]):
                    continue
                mut = wt[:pos] + b + wt[pos + 1:]
                had = "ATG" in wt[max(0, pos - 2):pos + 3]
                has = "ATG" in mut[max(0, pos - 2):pos + 3]
                if has and not had:
                    creates.append(grid[bi, pos])
                elif had and not has:
                    destroys.append(grid[bi, pos])
        summary[gene] = {
            "wild_type_predicted_mrl": round(float(base_pred[k]), 4),
            "clinvar_changes_marked": [{"position": p, "new_base": b,
                                        "predicted_delta": round(float(grid[BASES.index(b), p]), 4)}
                                       for p, b in changed],
            "mean_delta_changes_creating_atg": round(float(np.mean(creates)), 4) if creates else None,
            "n_creating_atg": len(creates),
            "mean_delta_changes_destroying_atg": round(float(np.mean(destroys)), 4) if destroys else None,
            "n_destroying_atg": len(destroys),
            "mean_delta_all_changes": round(float(np.nanmean(grid)), 4),
        }
        ax.set_xlabel("position (nt from the cap)")

    fig.tight_layout()
    save(fig, "fig3_saturation_mutagenesis")
    plt.close(fig)
    notes["fig3_saturation_mutagenesis"] = {
        "genes": summary,
        "expectation": "the largest effects create or destroy an ATG",
    }
    print("  fig3", {g: v["mean_delta_changes_creating_atg"] for g, v in summary.items()}, flush=True)


def fig4_saliency(model, seqs, notes):
    sal = model.saliency(seqs)
    with_atg = [s for s in seqs if "ATG" in s]
    without = [s for s in seqs if "ATG" not in s]
    sal_with = model.saliency(with_atg[:800]) if len(with_atg) >= 50 else None
    sal_without = model.saliency(without[:800]) if len(without) >= 50 else None

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(range(UTR_LEN), sal, color=COLORS["in"], lw=1.6, label="all sequences")
    if sal_with is not None:
        ax.plot(range(UTR_LEN), sal_with, color=COLORS["out1"], lw=1.1, ls="--",
                label="with an upstream ATG (n=%d)" % min(800, len(with_atg)))
    if sal_without is not None:
        ax.plot(range(UTR_LEN), sal_without, color=COLORS["flat"], lw=1.1, ls=":",
                label="no upstream ATG (n=%d)" % min(800, len(without)))
    ax.set_xlabel("position (nt from the cap); the CDS begins at 50")
    ax.set_ylabel("mean |gradient| (MRL units)")
    ax.set_title("Which positions the network uses (n = %d sequences)" % len(seqs))
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig4_saliency")
    plt.close(fig)

    notes["fig4_saliency"] = {
        "mean_last10_over_mean_first10": round(float(sal[-10:].mean() / sal[:10].mean()), 4),
        "argmax_position": int(np.argmax(sal)),
        "per_position": [round(float(v), 5) for v in sal],
        "expectation": "the last ~10 nt before the CDS carry the most weight",
        # Post-hoc, and labelled as such: the expectation above was written before the
        # figure and fails on the whole population. Splitting by whether the sequence has
        # an upstream ATG at all says where it does hold.
        "post_hoc_by_subset": {
            "with_upstream_atg": None if sal_with is None else {
                "last10_over_first10": round(float(sal_with[-10:].mean() / sal_with[:10].mean()), 4),
                "argmax_position": int(np.argmax(sal_with)),
                "overall_mean": round(float(sal_with.mean()), 4),
            },
            "no_upstream_atg": None if sal_without is None else {
                "last10_over_first10": round(float(sal_without[-10:].mean() / sal_without[:10].mean()), 4),
                "argmax_position": int(np.argmax(sal_without)),
                "overall_mean": round(float(sal_without.mean()), 4),
            },
        },
        "per_position_with_atg": None if sal_with is None else [round(float(v), 5) for v in sal_with],
        "per_position_no_atg": None if sal_without is None else [round(float(v), 5) for v in sal_without],
    }
    print("  fig4 last10/first10 =", notes["fig4_saliency"]["mean_last10_over_mean_first10"], flush=True)


def fig5_coefficients(notes):
    coefs = pd.read_csv(os.path.join(RESULTS, "baseline_coefficients.csv")).head(15)
    coefs = coefs.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = ["#c0392b" if v < 0 else "#1b6ca8" for v in coefs["coef_standardised"]]
    ax.barh(coefs["feature"], coefs["coef_standardised"], color=colors)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_xlabel("ridge coefficient (MRL per 1 SD of the feature)")
    ax.set_title("What the interpretable baseline leans on (top 15)")
    fig.tight_layout()
    save(fig, "fig5_baseline_coefficients")
    plt.close(fig)
    notes["fig5_baseline_coefficients"] = {"source": "results/baseline_coefficients.csv"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--n-scan", type=int, default=N_SCAN)
    args = ap.parse_args()

    os.makedirs(FIGURES, exist_ok=True)
    t0 = time.time()
    rnd = pd.read_parquet(os.path.join(PROC, "random.parquet"), columns=["utr", "rl", "split"])
    train_rl = rnd.loc[rnd["split"] == "train", "rl"].to_numpy(np.float64)
    model = Model(args.lr, float(train_rl.mean()), float(train_rl.std()))

    test = rnd[rnd["split"] == "test"]
    seqs = test["utr"].sample(n=min(args.n_scan, len(test)), random_state=SEED).tolist()
    print("scanning with %d test sequences" % len(seqs), flush=True)

    notes = {"generated": time.strftime("%Y-%m-%d %H:%M"), "lr": args.lr,
             "n_scan_sequences": len(seqs), "seeds": _train.SEEDS}
    fig1_atg_scan(model, seqs, notes)
    fig2_kozak(model, seqs, notes)
    fig3_mutagenesis(model, notes)
    fig4_saliency(model, seqs, notes)
    fig5_coefficients(notes)

    notes["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(RESULTS, "figure_notes.json"), "w", encoding="utf-8") as fh:
        json.dump(notes, fh, indent=1, ensure_ascii=False)
    print("\nwrote 5 figures to figures/ and results/figure_notes.json in %.0f s" % notes["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
