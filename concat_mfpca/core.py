"""Joint PCA across several co-registered curves by concatenation: concatenate
several curves (e.g. the X/Y/Z components of a force signal, or any set of
curves observed on the same subjects over the same grid) into one long
vector per subject and run a single PCA/SVD on that, so each joint PC can
capture a mode of co-variation across curves at once -- something separate
per-curve PCAs can't do.

Each curve is centered and scaled to unit total variance before
concatenation (weight = 1/sqrt(sum_t Var(curve[:, t]))), since raw magnitude
often differs a lot across curves (e.g. vertical >> anterior-posterior >>
medial-lateral ground reaction force) -- without this, an unweighted
concatenation is dominated almost entirely by whichever curve has the
largest raw scale, not whichever actually varies most informatively across
subjects.
"""
import numpy as np


def fit_concat_mfpca(curve_mats, n_components=5):
    """Fit a joint (multivariate) FPCA across several curves by
    concatenation.

    Parameters
    ----------
    curve_mats : dict[str, np.ndarray]
        Maps a curve/axis name -> an (n_samples, n_points) array. All arrays
        must share the same n_samples and n_points, and row i in every array
        must refer to the same subject (i.e. already aligned/sorted the same
        way across curves) -- this function does no subject matching itself.
    n_components : int, default 5
        Number of joint PCs to keep (truncated to min(n_components, rank)).

    Returns
    -------
    dict with keys:
        axes             -- list of curve names, in concatenation order
        n_points         -- points per curve
        n_samples        -- rows
        mean_curve       -- dict[axis] -> (n_points,) mean curve
        scale            -- dict[axis] -> weight applied before concatenation
                             (1/sqrt(total variance) of that curve)
        components       -- (n_components, n_points*len(axes)) right singular
                             vectors (joint eigenfunctions, in the scaled/
                             concatenated space)
        singular_values  -- (n_components,) singular values, truncated
        var_explained    -- (n_samples,) fraction of variance per PC, FULL
                             (not truncated -- use for scree plots)
        scores           -- (n_samples, n_components) PC scores
    """
    axes = list(curve_mats.keys())
    if not axes:
        raise ValueError("curve_mats is empty")

    shapes = {ax: curve_mats[ax].shape for ax in axes}
    first_shape = shapes[axes[0]]
    if any(s != first_shape for s in shapes.values()):
        raise ValueError(f"all curves must share the same (n_samples, n_points) shape, got {shapes}")

    n_samples, n_points = first_shape

    mean_curve, scale, scaled_parts = {}, {}, []
    for ax in axes:
        M = curve_mats[ax]
        mean = M.mean(axis=0)
        Mc = M - mean
        total_var = Mc.var(axis=0, ddof=1).sum()
        w = 1.0 / np.sqrt(total_var)
        mean_curve[ax] = mean
        scale[ax] = w
        scaled_parts.append(Mc * w)

    concat = np.hstack(scaled_parts)
    U, S, Vt = np.linalg.svd(concat, full_matrices=False)
    var_explained = (S ** 2) / np.sum(S ** 2)

    n_comp = min(n_components, len(S))
    scores = concat @ Vt[:n_comp].T

    return {
        "axes": axes, "n_points": n_points, "n_samples": n_samples,
        "mean_curve": mean_curve, "scale": scale,
        "components": Vt[:n_comp], "singular_values": S[:n_comp],
        "var_explained": var_explained, "scores": scores,
    }


def eigenfunction_band(fit, pc_index, axis, n_sd=2):
    """Mean curve +/- n_sd*SD perturbation along one joint PC, for one curve/
    axis, scaled back to that curve's original (un-normalized) units -- the
    "mean +/- 2SD" eigenfunction plot standard in FPCA, for visualizing what
    a joint PC actually looks like on each original curve.

    Parameters
    ----------
    fit : dict
        Output of fit_concat_mfpca.
    pc_index : int
        0-based index of the joint PC to visualize (0 = PC1, 1 = PC2, ...).
    axis : str
        Which curve (must be a key of fit["axes"]) to return the band for.
    n_sd : float, default 2
        How many standard deviations of that PC's score distribution to
        perturb the mean curve by.

    Returns
    -------
    (mean, mean_plus, mean_minus) : each an (n_points,) np.ndarray
    """
    n_points = fit["n_points"]
    i = fit["axes"].index(axis)
    loading = fit["components"][pc_index][i * n_points:(i + 1) * n_points] / fit["scale"][axis]
    pc_sd = fit["singular_values"][pc_index] / np.sqrt(fit["n_samples"] - 1)
    mean = fit["mean_curve"][axis]
    return mean, mean + n_sd * pc_sd * loading, mean - n_sd * pc_sd * loading
