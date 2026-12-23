"""Count-variance law figure for the supplementary material (fig:idf-calib-varlaw).

Plots the per-feature variance Var(z_hat_t) against the mean rate p(t) of the
BoWav features, in log10-log10 space with the OLS fit. There are three panels:
the source (Emotion study train split), Cue and EPIC (full-length ICs). Each
domain is fitted on its own active features (mean > 1e-6 and var > EPS). This
mask reproduces the published slopes 1.15 / 1.18 / 1.14.

The script also prints the numbers quoted in the section "Empirical Validation
of the Count-Variance Law" of main.tex: the active-feature counts, the slopes,
the median data-driven exponent and the median residual variance mismatch at
alpha = 0, 0.5 and 1. The last two are pairwise quantities, computed on the
features active in both the source and the target, as in
notebooks/idf_calibration/variance_stabilization_test.py.

The slope is invariant to the log base, so log10 (plot) and ln (the reference
script) give the same value.

Run from the repo root:
    .venv/bin/python scripts/plot_idf_calib_varlaw.py
"""

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "notebooks" / "idf_calibration"))
from variance_stabilization_test import (  # noqa: E402
    BASE,
    EPS,
    load_rows,
    mean_var,
    premise_slope,
)

OUT = REPO_ROOT / "paper" / "icwaves_TBME" / "img" / "idf_calib_varlaw.pdf"
PREVIEW = REPO_ROOT / "results" / "idf_calibration" / "idf_calib_varlaw_preview.png"

# (key, panel title, npz path, color)
DOMAINS = [
    ("source", "Source (Emotion)",
     REPO_ROOT / f"data/emotion_study/bowav/train/{BASE}.npz", "0.45"),
    ("cue", "Cue", REPO_ROOT / f"data/cue/bowav/full/{BASE}.npz", "tab:blue"),
    ("epic", "EPIC", REPO_ROOT / f"data/epic/bowav/full/{BASE}.npz", "tab:green"),
]


def active(mean, var):
    """Features that are active and non-degenerate in one domain."""
    return (mean > 1e-6) & (var > EPS)


def print_text_numbers(stats):
    """Print the numbers quoted in the supplementary text."""
    print("Active features / slope (per-domain mask):")
    for key, (mean, var) in stats.items():
        m = active(mean, var)
        print(f"  {key:6s}: {int(m.sum())}/{len(m)} active, "
              f"slope = {premise_slope(mean, var, m):.3f}")

    mS, vS = stats["source"]
    for tgt in ("cue", "epic"):
        mT, vT = stats[tgt]
        m = active(mS, vS) & active(mT, vT)
        lrho = np.log(mS[m] / mT[m])
        good = np.abs(lrho) > 1e-3
        alpha = 0.5 * np.log(vS[m][good] / vT[m][good]) / lrho[good]
        base = np.log(vT[m] / vS[m])
        mism = {a: np.median(np.abs(2 * a * lrho + base)) for a in (0.0, 0.5, 1.0)}
        print(f"Source vs {tgt} ({int(m.sum())} shared active features):")
        print(f"  median alpha* = {np.median(alpha):.3f}")
        print("  median |log(rho^(2a) Var_T / Var_S)|: "
              + ", ".join(f"a={a:g}: {v:.3f}" for a, v in mism.items()))


def main():
    stats = {key: mean_var(load_rows(path)) for key, _, path, _ in DOMAINS}
    print_text_numbers(stats)

    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.45), sharex=True, sharey=True)
    for ax, (key, title, _, color) in zip(axes, DOMAINS):
        mean, var = stats[key]
        m = active(mean, var)
        x, y = np.log10(mean[m]), np.log10(var[m])
        slope = premise_slope(mean, var, m)
        intercept = y.mean() - slope * x.mean()
        ax.scatter(x, y, s=1.2, alpha=0.3, color=color, linewidths=0,
                   rasterized=True)
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, intercept + slope * xs, color="k", lw=0.9,
                label=f"slope = {slope:.2f}")
        ax.set_title(title, pad=2)
        ax.set_xlabel(r"$\log_{10} p(t)$", labelpad=1)
        ax.legend(loc="upper left", handlelength=1.0, handletextpad=0.4,
                  borderpad=0.3, borderaxespad=0.3, frameon=True)
        ax.grid(alpha=0.3, lw=0.4)
        ax.tick_params(length=2, pad=1.5)
    axes[0].set_ylabel(r"$\log_{10}\,\mathrm{Var}(\hat{z}_t)$", labelpad=1)
    axes[0].set_xticks([-6, -4, -2])
    fig.tight_layout(pad=0.2, w_pad=0.4)

    orig = OUT.with_suffix(".pdf.orig")
    if OUT.exists() and not orig.exists():
        shutil.copy2(OUT, orig)
        print(f"Backed up original figure to {orig}")
    fig.savefig(OUT, dpi=600)
    PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PREVIEW, dpi=300)
    print(f"Wrote {OUT}\nWrote {PREVIEW}")


if __name__ == "__main__":
    main()
