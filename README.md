# concat-mfpca

Joint PCA across several co-registered curves (e.g. the X/Y/Z components of a
force signal, or any other set of curves measured on the same subjects over
the same grid), so you can find modes of variation that span multiple curves
at once — something a separate PCA on each curve can't do.

## How it works

1. **Center and scale each curve.** For every curve, subtract its mean and
   scale it to unit total variance (weight = `1/sqrt(sum_t Var(curve[:, t]))`).
   This step matters because real multi-channel curve data often has very
   different raw amplitude across channels (e.g. vertical ground reaction
   force is typically 5–50x the amplitude of the anterior-posterior and
   medial-lateral components) — without it, the next step would be dominated
   almost entirely by whichever curve has the largest raw scale, not
   whichever actually varies most informatively across subjects.
2. **Concatenate.** Stack the scaled curves end to end into one long vector
   per subject (`n_points * n_curves` long).
3. **Run PCA (SVD) on the concatenated vectors.** Each resulting principal
   component is a joint eigenfunction spanning all the curves at once (e.g.
   "curve A goes up exactly when curve B goes down" can show up as a single
   component), with a PC score per subject.
4. **Map a component back onto one curve, for plotting.** `eigenfunction_band`
   takes one PC and one curve name and returns that curve's mean ± *n* SD
   along that PC, un-scaled back to the curve's original units — the
   standard "mean ± 2SD" plot used to show what a PC actually looks like.

## Installation

```bash
pip install .
# or, to also be able to run examples/basic_usage.py:
pip install ".[examples]"
```

Core dependency: `numpy` only. (`matplotlib` is only needed for
`examples/basic_usage.py`.)

## Quick start

```python
import numpy as np
from concat_mfpca import fit_concat_mfpca, eigenfunction_band

# curve_mats: dict[curve_name -> (n_samples, n_points) array].
# All arrays must share the same shape, and row i must be the same subject
# in every array (align/sort them yourself before calling this).
curve_mats = {
    "X": X,  # (n_samples, n_points)
    "Y": Y,
    "Z": Z,
}

fit = fit_concat_mfpca(curve_mats, n_components=5)

fit["scores"]          # (n_samples, 5) -- each subject's joint PC1-5 scores
fit["var_explained"]   # fraction of total variance per PC (full, for a scree plot)
fit["components"]      # (5, n_points * n_curves) -- the joint eigenfunctions

# visualize what joint PC1 looks like on curve "Z", as a mean +/- 2SD band:
mean, hi, lo = eigenfunction_band(fit, pc_index=0, axis="Z", n_sd=2)
```

See `examples/basic_usage.py` for a full runnable example (synthetic data,
scree plot, eigenfunction band plot).

## API

### `fit_concat_mfpca(curve_mats, n_components=5)`

Fits the joint MFPCA.

**Parameters**
- `curve_mats` (`dict[str, np.ndarray]`) — curve name → `(n_samples, n_points)`
  array. All arrays must share the same shape; row `i` must refer to the same
  subject across all curves (this function does no subject matching/alignment
  of its own).
- `n_components` (`int`, default `5`) — number of joint PCs to keep (silently
  truncated to `min(n_components, rank)`).

**Returns** a `dict`:

| key | shape | meaning |
|---|---|---|
| `axes` | list of `str` | curve names, in concatenation order |
| `n_points` | `int` | points per curve |
| `n_samples` | `int` | rows |
| `mean_curve` | `dict[axis -> (n_points,)]` | per-curve mean, used to un-center |
| `scale` | `dict[axis -> float]` | per-curve normalization weight applied before concatenation |
| `components` | `(n_components, n_points * n_curves)` | joint eigenfunctions, in the scaled/concatenated space |
| `singular_values` | `(n_components,)` | singular values, truncated |
| `var_explained` | `(n_samples,)` | fraction of variance per PC, **full** (not truncated — use for scree plots) |
| `scores` | `(n_samples, n_components)` | each subject's joint PC scores |

### `eigenfunction_band(fit, pc_index, axis, n_sd=2)`

Returns `(mean, mean + n_sd*SD, mean - n_sd*SD)` for one curve, in that
curve's **original** (un-normalized) units — the standard "mean ± 2SD"
eigenfunction visualization in FPCA, showing what a joint PC actually looks
like when projected back onto one of the original curves.

- `fit` — output of `fit_concat_mfpca`.
- `pc_index` (`int`) — 0-based index of the PC to visualize (`0` = PC1).
- `axis` (`str`) — which curve to return the band for (must be a key of
  `fit["axes"]`).
- `n_sd` (`float`, default `2`) — how many standard deviations of that PC's
  score distribution to perturb the mean curve by.

## Notes / limitations

- Curves must already be on a common, aligned grid (same `n_points`, same
  registration across subjects) — this package does no curve registration or
  resampling itself.
- `scores` are computed on the full input in one shot (not cross-validated).
  If you plan to correlate/regress `scores` against an outcome measured on
  the *same* subjects, be aware that (unlike a cross-validated embedding) the
  PCA basis itself was fit using every subject's own data — this is standard
  practice for PCA (which can't really "overfit" the way a flexible nonlinear
  model can) but is worth keeping in mind if you're comparing against a model
  class that *can* overfit.
- Not a general FDA toolbox — no smoothing, no missing-data handling, no
  registration. It does exactly one thing: joint PCA across pre-aligned
  curves via concatenation.

## License

No license file is included yet — add one appropriate to your institution's
policy before publishing (e.g. MIT for a permissive open release).
