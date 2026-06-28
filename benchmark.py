"""Benchmark off-the-shelf interpolators / non-parametric regressors on a sparse,
partitioned scalar surface, via per-bucket leave-one-out cross-validation.

Data: a tidy table with columns  k1, k2, k3, x, y, z
  - (k1, k2, k3): discrete categorical keys defining a partition ("bucket")
  - (x, y):       continuous coordinates within a bucket
  - z:            scalar response to interpolate

Usage:
    python benchmark.py data.csv
    python benchmark.py data.parquet --min-pts 6 --knn 5

Outputs two summaries to stdout:
  1. LOO mean-absolute-error per method, plus in-hull coverage (cov_*)
  2. Per-axis monotonicity (Spearman rho) distribution across buckets

No method here shares information across buckets, and none requires a regular grid.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.neighbors import KNeighborsRegressor
from scipy.interpolate import (
    LinearNDInterpolator,
    NearestNDInterpolator,
    CloughTocher2DInterpolator,
    RBFInterpolator,
)
from scipy.stats import spearmanr

KEYS = ["k1", "k2", "k3"]


# --- builders: each returns a callable f(x, y) -> float fitted on (points, values) ---

def _scipy_xy(f):
    return lambda x, y: float(f(x, y))


def _rbf(**kw):
    def build(p, v):
        f = RBFInterpolator(p, v, **kw)
        return lambda x, y: float(f([[x, y]])[0])
    return build


def _sk(est):
    def build(p, v):
        k = est.get_params().get("n_neighbors")
        params = {"n_neighbors": min(k, len(p))} if k else {}
        e = clone(est).set_params(**params).fit(p, v)
        return lambda x, y: float(e.predict([[x, y]])[0])
    return build


def make_builders(knn_k: int) -> dict:
    return {
        "linear":   lambda p, v: _scipy_xy(LinearNDInterpolator(p, v)),
        "nearest":  lambda p, v: _scipy_xy(NearestNDInterpolator(p, v)),
        "cubic_ct": lambda p, v: _scipy_xy(CloughTocher2DInterpolator(p, v)),
        "tps":      _rbf(kernel="thin_plate_spline"),
        "rbf_lin":  _rbf(kernel="linear"),
        "knn_dist": _sk(KNeighborsRegressor(n_neighbors=knn_k, weights="distance")),
    }


# --- leave-one-out cross-validation per bucket ---

def loo_errors(g: pd.DataFrame, build) -> np.ndarray:
    xy = g[["x", "y"]].to_numpy(float)
    z = g["z"].to_numpy(float)
    errs = []
    for i in range(len(g)):
        mask = np.arange(len(g)) != i
        try:
            f = build(xy[mask], z[mask])
            pred = f(xy[i, 0], xy[i, 1])
        except Exception:
            pred = np.nan
        if np.isfinite(pred):              # skip points the method can't predict (outside hull)
            errs.append(abs(pred - z[i]))
    return np.asarray(errs)


def compare(df: pd.DataFrame, builders: dict, min_pts: int) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(KEYS):
        if len(g) < min_pts:
            continue
        row = dict(zip(KEYS, key))
        row["n"] = len(g)
        for name, build in builders.items():
            e = loo_errors(g, build)
            row[f"mae_{name}"] = e.mean() if len(e) else np.nan
            row[f"cov_{name}"] = len(e) / len(g)    # fraction predictable (in-hull)
        rows.append(row)
    return pd.DataFrame(rows)


# --- monotonicity (Spearman rho per axis, per bucket) ---

def bucket_monotonicity(df: pd.DataFrame, min_pts: int) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(KEYS):
        if len(g) < min_pts:
            continue
        rho_x, _ = spearmanr(g["x"], g["z"])
        rho_y, _ = spearmanr(g["y"], g["z"])
        rows.append((*key, len(g), rho_x, rho_y))
    return pd.DataFrame(rows, columns=KEYS + ["n", "rho_x", "rho_y"])


def load(path: str) -> pd.DataFrame:
    if path.endswith((".parquet", ".pq")):
        df = pd.read_parquet(path)
    elif path.endswith((".feather", ".ft")):
        df = pd.read_feather(path)
    else:
        df = pd.read_csv(path)
    missing = set(KEYS + ["x", "y", "z"]) - set(df.columns)
    if missing:
        raise SystemExit(f"input is missing required columns: {sorted(missing)}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", help="path to a tidy table (csv/parquet/feather) with k1,k2,k3,x,y,z")
    ap.add_argument("--min-pts", type=int, default=6, help="min points per bucket to evaluate")
    ap.add_argument("--knn", type=int, default=5, help="k for KNeighborsRegressor")
    args = ap.parse_args()

    df = load(args.data)
    builders = make_builders(args.knn)

    cmp = compare(df, builders, args.min_pts)
    print("=== LOO mean absolute error per method (across buckets) ===")
    print(cmp.filter(like="mae_").describe().round(4))
    print("\n=== in-hull coverage per method (fraction of points predictable) ===")
    print(cmp.filter(like="cov_").mean().round(3))
    methods = [c[len("mae_"):] for c in cmp.columns if c.startswith("mae_")]
    mae = cmp[[f"mae_{m}" for m in methods]]
    winner = mae.idxmin(axis=1).str[len("mae_"):]
    print("\n=== buckets won per method (lowest LOO MAE) ===")
    print(winner.value_counts())

    mono = bucket_monotonicity(df, args.min_pts)
    print("\n=== monotonicity (Spearman rho) distribution across buckets ===")
    print(mono[["rho_x", "rho_y"]].describe().round(3))
    print("frac strongly monotone in x:", round((mono.rho_x.abs() > 0.9).mean(), 3))
    print("frac strongly monotone in y:", round((mono.rho_y.abs() > 0.9).mean(), 3))


if __name__ == "__main__":
    main()
