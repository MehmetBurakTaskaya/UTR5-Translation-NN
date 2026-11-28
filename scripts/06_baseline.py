"""A3: the interpretable baseline -- ridge regression on the 38 features of M6.

The analysis plan fixes alpha by 5-fold cross-validation on the TRAINING
set only, and that the test set is touched once, at A5. So this script reports training and
validation numbers and nothing else: it never reads the rows whose split is 'test' or
'tail'. It writes the fitted model, the chosen alpha, the coefficients and the validation
metrics, which A5 then uses as they are.

Run from the project root:  python -I scripts/06_baseline.py
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
FEATURE_NAMES = import_module("05_features").FEATURE_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")

ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]   # M6
SEED = 1337


def metrics(y, pred):
    """The three numbers M4 asks for, in M4's definitions."""
    linreg = stats.linregress(y, pred)
    return {
        "pearson_r2": float(linreg.rvalue ** 2),
        "r2_score": float(r2_score(y, pred)),
        "spearman_rho": float(stats.spearmanr(y, pred).statistic),
        "n": int(len(y)),
    }


def main():
    t0 = time.time()
    meta = pd.read_parquet(os.path.join(PROC, "random.parquet"), columns=["rl", "split"])
    X_all = pd.read_parquet(os.path.join(PROC, "features_random.parquet"))
    assert list(X_all.columns) == list(FEATURE_NAMES), "feature columns moved"
    assert len(X_all) == len(meta)

    is_train = (meta["split"] == "train").to_numpy()
    is_val = (meta["split"] == "val").to_numpy()
    # The test and tail rows are deliberately not materialised here.
    X_train = X_all.to_numpy(dtype=np.float64)[is_train]
    X_val = X_all.to_numpy(dtype=np.float64)[is_val]
    y_train = meta["rl"].to_numpy(dtype=np.float64)[is_train]
    y_val = meta["rl"].to_numpy(dtype=np.float64)[is_val]
    print("train %s  val %s" % (X_train.shape, X_val.shape))

    # Features are standardised on the training set; so is the target (M4).
    x_scaler = StandardScaler().fit(X_train)
    y_mean, y_sd = float(y_train.mean()), float(y_train.std())
    Xt = x_scaler.transform(X_train)
    Xv = x_scaler.transform(X_val)
    yt = (y_train - y_mean) / y_sd

    # alpha by 5-fold CV on the training set only.
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = {}
    for alpha in ALPHAS:
        scores = []
        for tr, te in kf.split(Xt):
            m = Ridge(alpha=alpha).fit(Xt[tr], yt[tr])
            scores.append(float(stats.linregress(yt[te], m.predict(Xt[te])).rvalue ** 2))
        cv[alpha] = {"mean_pearson_r2": float(np.mean(scores)), "sd": float(np.std(scores))}
        print("  alpha %-8g cv pearson r2 = %.4f" % (alpha, cv[alpha]["mean_pearson_r2"]))
    best_alpha = max(ALPHAS, key=lambda a: cv[a]["mean_pearson_r2"])
    print("chosen alpha:", best_alpha)

    model = Ridge(alpha=best_alpha).fit(Xt, yt)
    pred_train = model.predict(Xt) * y_sd + y_mean
    pred_val = model.predict(Xv) * y_sd + y_mean

    report = {
        "stage": "A3 baseline (ridge on 38 interpretable features)",
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "n_features": len(FEATURE_NAMES),
        "alpha_grid": ALPHAS,
        "alpha_cv": {str(k): v for k, v in cv.items()},
        "alpha_chosen": best_alpha,
        "target_scaler": {"mean": y_mean, "sd": y_sd, "fit_on": "train"},
        "train": metrics(y_train, pred_train),
        "val": metrics(y_val, pred_val),
        "seconds": round(time.time() - t0, 1),
        "note": "test and tail rows were not read; they are evaluated once, at A5.",
    }

    # Coefficients in the standardised feature space: directly comparable to each other.
    coefs = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "coef_standardised": model.coef_ * y_sd,   # in MRL units per 1 SD of the feature
    })
    coefs["abs"] = coefs["coef_standardised"].abs()
    coefs = coefs.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)

    os.makedirs(RESULTS, exist_ok=True)
    coefs.to_csv(os.path.join(RESULTS, "baseline_coefficients.csv"), index=False)
    with open(os.path.join(RESULTS, "baseline_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    np.savez(
        os.path.join(RESULTS, "baseline_model.npz"),
        coef=model.coef_, intercept=model.intercept_,
        x_mean=x_scaler.mean_, x_scale=x_scaler.scale_,
        y_mean=y_mean, y_sd=y_sd, alpha=best_alpha,
        feature_names=np.asarray(FEATURE_NAMES),
    )

    print("\n" + json.dumps({k: report[k] for k in ("train", "val", "alpha_chosen")}, indent=1))
    print("\ntop 12 coefficients (MRL per 1 SD of the feature):")
    print(coefs.head(12).to_string(index=False))
    print("\nwrote results/baseline_report.json, baseline_coefficients.csv, baseline_model.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
