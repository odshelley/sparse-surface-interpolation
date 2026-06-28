# Research Plan: Interpolating a Sparse, Partitioned Scalar Surface

## 1. Problem statement

We hold a precomputed scalar surface used for fast lookup (not recomputation). The
surface is partitioned by discrete categorical keys `(k1, k2, k3)`. Within each
partition ("bucket") we have a sparse set of points over a continuous,
low-dimensional coordinate space `(x, y)` with an associated scalar response `z`.

Empirically:

- **Linear** interpolation performs well.
- **Standard cubic** performs only "okay".
- **PCHIP** (monotone piecewise cubic) is acceptable.

This pattern points away from a globally smooth surface and toward one whose main
exploitable structure — if any — is **monotonicity** with respect to `x` and/or
`y`. Cubic's overshoot on sparse, unevenly spaced nodes hurts; PCHIP's monotonicity
constraint suppresses that overshoot.

## 2. Scope and non-goals

**In scope**

- Backing the "linear performs well" claim with a reproducible accuracy metric.
- Determining empirically whether the surface is monotone (per axis, per bucket).
- If it is, imposing monotonicity via the minimal, dependency-free method.

**Explicit non-goals** (decided and ruled out)

- No smooth-derivative requirement — values are read directly off the surface, so
  derivative continuity does not matter here.
- No Gaussian Process / Kriging.
- No cross-bucket "borrowing" of surface shape (would make one bucket's value
  depend on another's data — unacceptable model risk).
- No high-dimensional / curse-of-dimensionality machinery — the continuous space
  is only 2D.

For scattered (non-grid) data, the linear method already generalises correctly via
**Delaunay triangulation + barycentric interpolation** (e.g. scipy
`LinearNDInterpolator`); this has been tried and is the working baseline. The open
questions are therefore narrow: (a) confirm linear is genuinely best, and (b) test
whether monotonicity holds.

## 3. Central research questions

> 1. Does **linear / Delaunay** interpolation actually beat the alternatives on a
>    reproducible held-out metric, per bucket?
> 2. Across the population of `(k1, k2, k3)` buckets, is `z` **monotone** in `x`
>    and/or `y` strongly and consistently enough to justify imposing monotonicity
>    as a structural prior?

The deliverable for each is a **distribution across buckets**, not a single global
statistic.

## 4. Method

### Step 0 — Define the expected direction

Fix what "monotone" means per key group (e.g. `z` expected to increase with `|y|`).
Without an agreed reference direction, a monotonicity score is meaningless.

### Step 1 — Visual inspection

For each bucket with enough points, plot:

- `z` vs `x`, faceted / coloured by `y`;
- `z` vs `y`, faceted / coloured by `x`.

Buckets are sparse, so a handful of scatter plots carry most of the signal and
guard against being misled by a summary statistic.

### Step 2 — Quantitative interpolator comparison (leave-one-out CV)

Confirm the headline claim instead of trusting it. For each bucket with at least a
few points, run **leave-one-out cross-validation**: drop each point in turn, rebuild
the interpolant from the rest, predict the held-out point, record the error. Compare
methods on the same folds.

```python
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, CloughTocher2DInterpolator

def loo_errors(g, build):
    xy = g[["x", "y"]].to_numpy(float)
    z  = g["z"].to_numpy(float)
    errs = []
    for i in range(len(g)):
        mask = np.arange(len(g)) != i
        try:
            f = build(xy[mask], z[mask])
            pred = f(xy[i, 0], xy[i, 1])
        except Exception:
            pred = np.nan
        if np.isfinite(pred):                 # skip points outside the convex hull
            errs.append(abs(pred - z[i]))
    return np.array(errs)

BUILDERS = {
    "linear": lambda p, v: LinearNDInterpolator(p, v),
    "cubic":  lambda p, v: CloughTocher2DInterpolator(p, v),
}

def compare(df, min_pts=6):
    rows = []
    for key, g in df.groupby(["k1", "k2", "k3"]):
        if len(g) < min_pts:
            continue
        row = {"k1": key[0], "k2": key[1], "k3": key[2], "n": len(g)}
        for name, build in BUILDERS.items():
            e = loo_errors(g, build)
            row[f"mae_{name}"] = e.mean() if len(e) else np.nan
            row[f"cov_{name}"] = len(e) / len(g)   # fraction predictable (in-hull)
        rows.append(row)
    return pd.DataFrame(rows)

cmp = compare(df)
print(cmp.filter(like="mae_").describe())
print("buckets where linear wins:", (cmp.mae_linear <= cmp.mae_cubic).mean())
```

`cov_*` matters as much as `mae_*`: Delaunay/linear returns NaN outside the convex
hull, so record how often each method can predict at all, not just its error when
it can. Decide an explicit extrapolation policy (nearest-neighbour fallback, clamp,
or refuse) rather than letting NaNs appear silently.

### Step 3 — Quantify monotonicity per bucket, per axis

For each bucket, compute a rank correlation (Spearman/Kendall) between each axis and
`z`. Study the **distribution of those scores across buckets**.

- If `rho(y, z)` clusters near ±1 almost everywhere → monotonicity in `y` is real
  and worth enforcing.
- If it smears around 0 → there is no exploitable prior; local interpolation
  (linear / Delaunay) is the honest ceiling.

```python
from scipy.stats import spearmanr

def bucket_monotonicity(df, min_pts=5):
    rows = []
    for key, g in df.groupby(["k1", "k2", "k3"]):
        if len(g) < min_pts:
            continue
        rho_x, _ = spearmanr(g["x"], g["z"])
        rho_y, _ = spearmanr(g["y"], g["z"])
        rows.append((*key, len(g), rho_x, rho_y))
    return pd.DataFrame(rows, columns=["k1", "k2", "k3", "n", "rho_x", "rho_y"])

m = bucket_monotonicity(df)
print(m[["rho_x", "rho_y"]].describe())
print("frac strongly monotone in x:", (m.rho_x.abs() > 0.9).mean())
print("frac strongly monotone in y:", (m.rho_y.abs() > 0.9).mean())
```

### Step 4 — Control for the confounder (only if Step 3 is ambiguous)

Marginal Spearman can be muddied when `x` and `y` co-vary within a bucket. If needed,
isolate one axis at roughly fixed values of the other:

- **Pairwise concordance with tolerance.** For all point pairs in a bucket close in
  one axis (`|Δx| < tol`), check whether `sign(Δy) == sign(Δz)`; report the
  concordant fraction.
- **Gradient-sign alternative.** Sample the gradient of the existing Delaunay
  interpolant on a grid and check sign consistency of `∂z/∂x` and `∂z/∂y` — reuses
  the interpolant already trusted.

## 5. Decision rule

- **Linear/Delaunay wins LOO and the surface is consistently monotone** → keep linear
  for prediction, and add **per-axis PCHIP** where you need a shape-preserving fit:
  minimal, no new dependencies, exactly the constraint being confirmed.
- **Not consistently monotone** → do not impose monotonicity; local interpolation is
  the ceiling.
- **Some other method wins LOO materially** → revisit, but only with a method that
  respects the non-goals above.

## 6. Deliverables

1. Per-bucket LOO error table per method (`mae_*`, in-hull coverage `cov_*`).
2. Per-bucket monotonicity table (`rho_x`, `rho_y`, point count).
3. Distribution summaries + fractions (linear-wins, strongly-monotone per axis).
4. A short recommendation with an explicit extrapolation policy.

## 7. Open inputs needed

- Actual column names / a sample row, to finalise the scripts.
- The expected monotone direction per key group (Step 0).

## Appendix A — Candidate methods (off-the-shelf)

All run through the same per-bucket leave-one-out harness in
[`benchmark.py`](benchmark.py); none shares information across buckets and none
needs a regular grid.

**Scattered interpolators (scipy.interpolate)**

- `LinearNDInterpolator` — Delaunay + barycentric; the working baseline.
- `NearestNDInterpolator` — k=1; use only as an out-of-hull extrapolation fallback.
- `CloughTocher2DInterpolator` — C¹ cubic on the triangulation; the correct
  scattered-data "cubic" (fairer than tensor-product cubic).
- `RBFInterpolator` — meshless. Parameter-light kernels: `thin_plate_spline`
  (no shape parameter) and `linear` (RBF cousin of the baseline). `smoothing > 0`
  regularizes instead of interpolating exactly. (Not a GP.)

**Neighbour regression (sklearn)**

- `KNeighborsRegressor(weights="distance")` — robust where triangulation is
  fragile; piecewise-constant-ish with flat extrapolation; cap `k` at points
  available.
- `RadiusNeighborsRegressor` — by radius; awkward under varying density.

**Monotonicity-enforcing (diagnostic only)**

- `sklearn.isotonic.IsotonicRegression` — exact 1D monotone fit per axis.
- `HistGradientBoostingRegressor(monotonic_cst=...)` — enforces per-feature
  monotonicity, but is data-starved per bucket and shares information across
  buckets when pooled (a non-goal). Use to check whether a monotone fit is even
  competitive, not as a shipping candidate.

**Deliberately excluded**

- Legacy `scipy.interpolate.Rbf` (superseded by `RBFInterpolator`).
- `SmoothBivariateSpline` / `bisplrep` (oscillate on sparse, uneven nodes).
- `RandomForest` / `DecisionTree` (blocky, flat extrapolation, pooling issues).
- `MLPRegressor`, Gaussian Processes, and cross-bucket kernel methods (non-goals).

Run: `python benchmark.py data.csv --min-pts 6 --knn 5`
