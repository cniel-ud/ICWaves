"""
Empirical test of the variance-stabilization / Hellinger-OT justification for the
sqrt (shrink0.5) IDF correction.

Advisor's argument
------------------
For count/TF-IDF features, Var(x_t) is proportional to the marginal frequency
p(t). Multiplying a feature by a constant c scales its variance by c^2, so
multiplying the target feature by rho^0.5 = sqrt(p_S/p_T) scales its variance by
exactly p_S/p_T, forcing target variances to MATCH source variances:
    Var(x_T * sqrt(p_S/p_T)) = (p_S/p_T) Var(x_T) ~ (p_S/p_T) p_T = p_S ~ Var(x_S).
This is the optimal-transport map under the Hellinger metric (which uses
sqrt-coordinates), justified as a first-order (per-feature Poisson/multinomial)
approximation.

rho = p_S/p_T = train_mean/target_mean, so rho^0.5 IS shrink0.5.

The argument rests on ONE empirical premise -- Var(x_t) ~ p(t) -- which then
implies the variance-matching exponent is exactly 0.5. We test both directly on
the BoWav rate features, DOMAIN-LEVEL (pooled), for source (emotion_study train)
vs each target (cue, epic).

Two tests:
  (1) PREMISE:  regress log Var(x_t) on log mean(x_t) across features. Slope ~ 1
      means Var ~ p (the count/TF-IDF variance law). Done per domain.
  (2) EXPONENT: the alpha that matches target variance to source variance solves
      rho^(2 alpha) Var_T = Var_S  ->  alpha = 0.5 * log(Var_S/Var_T)/log(rho).
      If Var ~ p exactly, Var_S/Var_T = p_S/p_T = rho and alpha = 0.5 identically.
      We report the per-feature distribution of this data-driven alpha (expect
      median ~ 0.5), and the median residual variance-mismatch
      |log(rho^(2a) Var_T / Var_S)| at a in {0 (none), 0.5 (sqrt), 1 (clip/full)}
      -- expect a=0.5 to minimize it.

Run:
    .venv/bin/python notebooks/idf_calibration/variance_stabilization_test.py
"""

# %%
from pathlib import Path

import numpy as np

ROOT = Path.home() / "personal_repos/ICWaves"
BASE = "random_forest_bowav_valSegLen300_cmmn-None_idf"  # BoWav is classifier-agnostic
EPS = 1e-12


def load_rows(path):
    """Flatten (n_ic, n_seg, n_feat) -> (n_ic*n_seg, n_feat) segment-level rate rows."""
    with np.load(path, allow_pickle=True) as f:
        bw = f["bowav"]
    return bw.reshape(-1, bw.shape[-1])


def mean_var(rows):
    return rows.mean(0), rows.var(0)


def premise_slope(mean, var, mask):
    """OLS slope of log var on log mean across features (expect ~1 for Var~p)."""
    x = np.log(mean[mask]); y = np.log(var[mask])
    x = x - x.mean(); y = y - y.mean()
    return float((x @ y) / (x @ x))


def analyze(target):
    src = load_rows(ROOT / f"data/emotion_study/bowav/train/{BASE}.npz")
    tgt = load_rows(ROOT / f"data/{target}/bowav/full/{BASE}.npz")
    mS, vS = mean_var(src)
    mT, vT = mean_var(tgt)

    # keep features active & non-degenerate in both domains
    m = (mS > 1e-6) & (mT > 1e-6) & (vS > EPS) & (vT > EPS)
    n = int(m.sum())
    rho = mS[m] / mT[m]                      # = p_S / p_T
    lrho = np.log(rho)
    good = np.abs(lrho) > 1e-3               # need a real shift to estimate alpha

    print(f"\n=== {target}  (source=emotion_study train; {n}/{len(mS)} active feats) ===")
    print(f"  PREMISE Var~p:  slope(log Var vs log mean)  source={premise_slope(mS, vS, m):.3f}  "
          f"target={premise_slope(mT, vT, m):.3f}   (1.0 == exact count/TF-IDF law)")

    # data-driven variance-matching exponent per feature
    alpha = 0.5 * np.log(vS[m][good] / vT[m][good]) / lrho[good]
    q = np.percentile(alpha, [25, 50, 75])
    print(f"  EXPONENT alpha* = 0.5 log(Var_S/Var_T)/log(rho)  over {good.sum()} shifted feats:")
    print(f"     median={q[1]:.3f}  IQR=[{q[0]:.3f}, {q[2]:.3f}]  mean={alpha.mean():.3f}   "
          f"(theory predicts 0.5)")

    # residual variance mismatch after rho^(2a) scaling, at a = 0, 0.5, 1
    print(f"  VARIANCE MISMATCH  median |log(rho^(2a) Var_T / Var_S)|:")
    base = np.log(vT[m] / vS[m])             # a = 0 (no correction)
    for a, tag in [(0.0, "none "), (0.5, "sqrt "), (1.0, "full ")]:
        mism = np.abs(2 * a * lrho + base)
        star = "  <-- sqrt (shrink0.5)" if a == 0.5 else ("  <-- full (clip target)" if a == 1.0 else "")
        print(f"     a={a:.1f} {tag}: {np.median(mism):.3f}{star}")


# %%
if __name__ == "__main__":
    for target in ["cue", "epic"]:
        analyze(target)
