"""A4: Optimus 5-Prime rebuilt in PyTorch, trained on CPU, exactly as M7 of the rule says.

The architecture is the paper's: three convolution layers of 120 filters with kernel 8 and
'same' padding, ReLU throughout, then a 40-node dense layer with 20% dropout and a single
linear output. Adam at the learning rate chosen on validation, MSE loss, batch 128.

What the rule fixes and this script therefore does not search: filter count, kernel length,
layer count, dropout, batch size. The only thing chosen is the learning rate, from two
candidates, on the validation set alone. Three seeds are trained at the chosen rate and the
reported number is their mean.

The test rows are never read here.

Usage (from the project root):
    python -I scripts/07_train_cnn.py --timing          # cost of one epoch, then stop
    python -I scripts/07_train_cnn.py --select-lr       # two runs, seed 1337, pick the lr
    python -I scripts/07_train_cnn.py --train --lr 1e-3 --seeds 1338 1339
"""

import argparse
import json
import os
import sys
import time

# torch MUST be imported before pandas on the development machine. The other order dies
# "OSError: [WinError 1114] ... Error loading torch\lib\c10.dll": pandas (through pyarrow)
# loads a conflicting Intel runtime first, and torch's own DLLs then fail to initialise.
# Reproduced on 2026-11-28: `python -c "import pandas; import torch"` fails,
# `python -c "import torch; import pandas"` is fine.
import torch
import torch.nn as nn

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(RESULTS, "models")

UTR_LEN = 50
BATCH = 128                      # M7
MAX_EPOCHS = 15                  # M7
PATIENCE = 2                     # M7
LR_CANDIDATES = [1e-3, 3e-4]     # M7
SEEDS = [1337, 1338, 1339]       # M7
NUC_INDEX = {"A": 0, "C": 1, "G": 2, "T": 3}


class Optimus(nn.Module):
    """Three conv layers of 120 filters, a 40-node dense layer, one linear output."""

    def __init__(self, nbr_filters=120, filter_len=8, nodes=40, dropout=0.2):
        super().__init__()
        pad = "same"
        self.conv = nn.Sequential(
            nn.Conv1d(4, nbr_filters, filter_len, padding=pad), nn.ReLU(),
            nn.Conv1d(nbr_filters, nbr_filters, filter_len, padding=pad), nn.ReLU(),
            nn.Conv1d(nbr_filters, nbr_filters, filter_len, padding=pad), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(nbr_filters * UTR_LEN, nodes), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(nodes, 1),
        )

    def forward(self, x):
        return self.head(self.conv(x)).squeeze(-1)


def one_hot_uint8(seqs):
    """(N, 4, 50) uint8. Kept small on purpose: converted to float per batch."""
    out = np.zeros((len(seqs), 4, UTR_LEN), dtype=np.uint8)
    for i, seq in enumerate(seqs):
        for j, base in enumerate(seq[:UTR_LEN]):
            idx = NUC_INDEX.get(base)
            if idx is not None:
                out[i, idx, j] = 1
    return out


def load_split():
    df = pd.read_parquet(os.path.join(PROC, "random.parquet"), columns=["utr", "rl", "split"])
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    Xtr = torch.from_numpy(one_hot_uint8(train["utr"].tolist()))
    Xva = torch.from_numpy(one_hot_uint8(val["utr"].tolist()))
    ytr = train["rl"].to_numpy(dtype=np.float32)
    yva = val["rl"].to_numpy(dtype=np.float32)
    # The target is scaled with the training set's own mean and sd (M4).
    mean, sd = float(ytr.mean()), float(ytr.std())
    return Xtr, torch.from_numpy((ytr - mean) / sd), Xva, yva, mean, sd


def evaluate(model, X, y_true, mean, sd):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            preds.append(model(X[i:i + 1024].float()).numpy())
    pred = np.concatenate(preds) * sd + mean
    mse = float(np.mean((pred - y_true) ** 2))
    return mse, float(stats.linregress(y_true, pred).rvalue ** 2), pred


def train_one(seed, lr, Xtr, ytr, Xva, yva, mean, sd, max_epochs=MAX_EPOCHS, log_path=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Optimus()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(seed)

    history, best = [], {"val_mse": float("inf"), "epoch": -1, "state": None}
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(len(Xtr))
        t0 = time.time()
        running = 0.0
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            xb = Xtr[idx].float()
            yb = ytr[idx]
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            running += float(loss) * len(idx)
        train_loss = running / len(order)
        val_mse, val_r2, _ = evaluate(model, Xva, yva, mean, sd)
        row = {
            "epoch": epoch, "train_loss_scaled": round(train_loss, 5),
            "val_mse": round(val_mse, 5), "val_pearson_r2": round(val_r2, 5),
            "seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        print("   seed %d lr %-7g epoch %2d  train %.4f  val mse %.4f  val r2 %.4f  %.0f s"
              % (seed, lr, epoch, train_loss, val_mse, val_r2, row["seconds"]), flush=True)
        if val_mse < best["val_mse"] - 1e-6:
            best = {"val_mse": val_mse, "val_pearson_r2": val_r2, "epoch": epoch,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= PATIENCE:
            print("   early stop: no improvement for %d epochs" % PATIENCE, flush=True)
            break

    model.load_state_dict(best["state"])
    result = {"seed": seed, "lr": lr, "best_epoch": best["epoch"],
              "best_val_mse": best["val_mse"], "best_val_pearson_r2": best["val_pearson_r2"],
              "epochs_run": len(history), "history": history,
              "n_parameters": sum(p.numel() for p in model.parameters())}
    if log_path:
        with open(log_path, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=1)
    return model, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--select-lr", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(MODELS, exist_ok=True)
    t0 = time.time()
    Xtr, ytr, Xva, yva, mean, sd = load_split()
    print("train %s  val %s  (loaded in %.0f s)" % (tuple(Xtr.shape), tuple(Xva.shape), time.time() - t0))
    print("target scaler from train: mean %.4f sd %.4f" % (mean, sd))

    if args.timing:
        model = Optimus()
        print("parameters:", sum(p.numel() for p in model.parameters()))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        n_batches = 200
        model.train()
        t = time.time()
        for i in range(n_batches):
            sl = slice(i * BATCH, (i + 1) * BATCH)
            opt.zero_grad()
            loss = loss_fn(model(Xtr[sl].float()), ytr[sl])
            loss.backward()
            opt.step()
        per_batch = (time.time() - t) / n_batches
        batches_per_epoch = int(np.ceil(len(Xtr) / BATCH))
        epoch_min = per_batch * batches_per_epoch / 60
        print("%.1f ms per batch of %d -> %d batches per epoch -> %.1f min per epoch"
              % (1000 * per_batch, BATCH, batches_per_epoch, epoch_min))
        print("one run of up to %d epochs: %.0f min" % (MAX_EPOCHS, epoch_min * MAX_EPOCHS))
        print("threads used:", torch.get_num_threads())
        return 0

    runs = []
    if args.select_lr:
        for lr in LR_CANDIDATES:
            print("\n== learning rate %g, seed %d" % (lr, SEEDS[0]))
            model, res = train_one(SEEDS[0], lr, Xtr, ytr, Xva, yva, mean, sd,
                                   log_path=os.path.join(RESULTS, "cnn_seed%d_lr%g.json" % (SEEDS[0], lr)))
            torch.save(model.state_dict(), os.path.join(MODELS, "cnn_seed%d_lr%g.pt" % (SEEDS[0], lr)))
            runs.append(res)
        best = min(runs, key=lambda r: r["best_val_mse"])
        print("\nchosen learning rate: %g (val mse %.4f vs %.4f)"
              % (best["lr"], best["best_val_mse"],
                 max(r["best_val_mse"] for r in runs)))
        with open(os.path.join(RESULTS, "cnn_lr_selection.json"), "w", encoding="utf-8") as fh:
            json.dump({"runs": [{k: v for k, v in r.items() if k != "history"} for r in runs],
                       "chosen_lr": best["lr"]}, fh, indent=1)
        return 0

    if args.train:
        if args.lr is None:
            raise SystemExit("--train needs --lr (the rate chosen on validation)")
        for seed in (args.seeds or SEEDS):
            print("\n== seed %d, lr %g" % (seed, args.lr))
            model, res = train_one(seed, args.lr, Xtr, ytr, Xva, yva, mean, sd,
                                   log_path=os.path.join(RESULTS, "cnn_seed%d_lr%g.json" % (seed, args.lr)))
            torch.save(model.state_dict(), os.path.join(MODELS, "cnn_seed%d_lr%g.pt" % (seed, args.lr)))
            runs.append(res)
        print("\nvalidation Pearson r2 by seed:",
              {r["seed"]: round(r["best_val_pearson_r2"], 4) for r in runs})
        return 0

    raise SystemExit("pick one of --timing, --select-lr, --train")


if __name__ == "__main__":
    sys.exit(main())
