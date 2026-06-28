# Sparse Surface Interpolation — Research Plan

A focused empirical study of how to interpolate a precomputed scalar surface that
is partitioned by discrete categorical keys and **sparse** within each partition.

- **State space.** Discrete keys `(k1, k2, k3)` each map to a low-dimensional
  continuous coordinate space `(x, y)` with a scalar response `z`.
- **Observed behaviour.** Linear interpolation performs well; standard cubic
  performs only "okay"; PCHIP is acceptable.
- **Working hypothesis.** The main structural prior worth imposing is
  **monotonicity** in one or both coordinates. This plan tests whether that prior
  is actually supported by the data before imposing it — and backs the "linear is
  best" claim with a reproducible cross-validation metric.

See [`research-plan.md`](research-plan.md) for the full plan.
