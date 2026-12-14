"""Runnable demo of concat_mfpca on synthetic data: 3 curves ("X", "Y", "Z"),
120 points each, 80 "subjects", where curve "Z" has ~50x the raw amplitude of
"X"/"Y" -- on purpose, to show why the per-curve variance-normalization
matters (try passing raw, un-normalized curves into a plain PCA instead and
the joint PCs will just track Z).

Requires matplotlib (pip install concat-mfpca[examples]), unlike the core
package which only needs numpy.

Run: python examples/basic_usage.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from concat_mfpca import fit_concat_mfpca, eigenfunction_band

rng = np.random.RandomState(0)
n_samples, n_points = 80, 120
t = np.linspace(0, 1, n_points)

# A single latent factor per subject drives correlated shape changes across
# all 3 curves (what a "joint PC" should recover), plus independent noise
# and curve-specific amplitude scale (Z >> X/Y, like vertical >> AP/ML GRF).
latent = rng.normal(size=n_samples)

curve_mats = {
    "X": 1.0 * np.sin(2 * np.pi * t)[None, :] * (1 + 0.3 * latent[:, None]) + 0.05 * rng.normal(size=(n_samples, n_points)),
    "Y": 1.0 * np.cos(2 * np.pi * t)[None, :] * (1 + 0.3 * latent[:, None]) + 0.05 * rng.normal(size=(n_samples, n_points)),
    "Z": 50.0 * np.sin(np.pi * t)[None, :] * (1 + 0.1 * latent[:, None]) + 1.0 * rng.normal(size=(n_samples, n_points)),
}

fit = fit_concat_mfpca(curve_mats, n_components=5)

print(f"n_samples={fit['n_samples']}  n_points={fit['n_points']}  axes={fit['axes']}")
print("per-axis normalization weight (1/sqrt(total_var)):",
      {ax: round(fit["scale"][ax], 4) for ax in fit["axes"]})
print("variance explained by PC1-5:", np.round(fit["var_explained"][:5] * 100, 1), "%")
print("cumulative:", f"{fit['var_explained'][:5].sum() * 100:.1f} %")

# ---------------------------------------------------------------- scree plot
cum = np.cumsum(fit["var_explained"]) * 100
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(range(1, 16), cum[:15], marker="o", markersize=4)
ax.set_xlabel("number of joint PCs")
ax.set_ylabel("cumulative variance explained (%)")
ax.set_title("Scree plot")
plt.tight_layout()
plt.savefig("scree.png", dpi=150)
print("Saved scree.png")

# ----------------------------------------------------- PC1 eigenfunction plot
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for i, ax_name in enumerate(fit["axes"]):
    mean, hi, lo = eigenfunction_band(fit, pc_index=0, axis=ax_name, n_sd=2)
    a = axes[i]
    a.plot(t, mean, color="k", label="mean")
    a.plot(t, hi, color="tab:red", linestyle="--", label="+2SD")
    a.plot(t, lo, color="tab:blue", linestyle="--", label="-2SD")
    a.set_title(f"{ax_name} (joint PC1)")
    a.legend(fontsize=8)
plt.tight_layout()
plt.savefig("pc1_eigenfunctions.png", dpi=150)
print("Saved pc1_eigenfunctions.png")
