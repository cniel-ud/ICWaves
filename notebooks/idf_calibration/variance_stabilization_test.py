"""
Empirical test of the variance-matching justification for the corrected
(sqrt(rho)) IDF reweighting.

Argument
--------
For sparse count/rate features, Var(x_t) is approximately proportional to the
marginal rate p(t) (first-order Poisson/multinomial approximation). Multiplying
a feature by a constant c scales its variance by c^2, so multiplying the target
feature by rho^0.5 = sqrt(p_S/p_T) scales its variance by p_S/p_T, which makes
the target variance match the source variance if the premise holds:
    Var(x_T * sqrt(p_S/p_T)) = (p_S/p_T) Var(x_T) ~ (p_S/p_T) p_T = p_S ~ Var(x_S).
(The advisor motivated this informally as a Hellinger / sqrt-coordinate
transport; that interpretation is not tested here.)

rho = p_S/p_T = source_mean/target_mean; w_t = rho_t^0.5 is the "corrected"
scheme of roc_brain_detector.make_corrected_idf_fn (legacy name "shrink0.5").

Data
----
Raw BoWav rates (not IDF-weighted, despite the "_idf" in the file names): one
row per 5-minute segment, 896 = 7 codebooks x 128 centroids, each codebook's
rates summing to 1. Source = emotion_study train; targets = cue, epic.
Everything is POOLED per dataset, so rho_t here is a dataset-level ratio,
whereas the method computes rho_t per target subject.
Features are kept if their mean and variance are non-negligible in both domains.

Tests
-----
  (1) PREMISE: OLS slope of log Var(x_t) on log mean(x_t) across features, per
      domain. Slope 1 would mean Var ~ p exactly.
  (2) EXPONENT: the alpha that matches target to source variance solves
      rho^(2 alpha) Var_T = Var_S  ->  alpha = 0.5 log(Var_S/Var_T) / log(rho),
      computed per feature with |log rho| > 1e-3. If Var ~ p^s, alpha = s/2,
      so alpha = 0.5 exactly only if s = 1.
  (3) MISMATCH: median |log(rho^(2a) Var_T / Var_S)| over the kept features,
      at a = 0 (no correction), 0.5 (corrected), and 1 (full ratio).

Results (current data)
----------------------
  Slope s = 1.14-1.18 (source and targets), so the premise holds only
  approximately; median alpha = 0.60-0.63 (s/2 = 0.57-0.59), IQR ~0.37-0.75.
  Mismatch: cue 4.54 / 1.53 / 3.58, epic 3.24 / 1.23 / 2.92 at a = 0 / 0.5 / 1.
  So a = 0.5 is best of the three tested values and close to the continuous
  minimum (1.0-1.1 at a = 0.62-0.66, not computed by this script); the full
  ratio (a = 1) over-corrects. The per-feature mean of alpha is unstable
  (0.31 cue, 1.19 epic) because of features with log(rho) near 0; use the median.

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
    """OLS slope of log var on log mean across features (1 for Var~p exactly)."""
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
          f"target={premise_slope(mT, vT, m):.3f}   (1.0 == exact Var~p law)")

    # data-driven variance-matching exponent per feature
    alpha = 0.5 * np.log(vS[m][good] / vT[m][good]) / lrho[good]
    q = np.percentile(alpha, [25, 50, 75])
    print(f"  EXPONENT alpha* = 0.5 log(Var_S/Var_T)/log(rho)  over {good.sum()} shifted feats:")
    print(f"     median={q[1]:.3f}  IQR=[{q[0]:.3f}, {q[2]:.3f}]  mean={alpha.mean():.3f}   "
          f"(0.5 if slope == 1; ~slope/2 otherwise)")

    # residual variance mismatch after rho^(2a) scaling, at a = 0, 0.5, 1 (tested values only)
    print(f"  VARIANCE MISMATCH  median |log(rho^(2a) Var_T / Var_S)|:")
    base = np.log(vT[m] / vS[m])             # a = 0 (no correction)
    for a, tag in [(0.0, "none "), (0.5, "corr "), (1.0, "full ")]:
        mism = np.abs(2 * a * lrho + base)
        star = "  <-- corrected (sqrt rho)" if a == 0.5 else ("  <-- full ratio" if a == 1.0 else "")
        print(f"     a={a:.1f} {tag}: {np.median(mism):.3f}{star}")


# %%
if __name__ == "__main__":
    for target in ["cue", "epic"]:
        analyze(target)
