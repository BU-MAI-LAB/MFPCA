import numpy as np
import pytest

from concat_mfpca import eigenfunction_band, fit_concat_mfpca


def _synthetic_curves(n_samples=40, n_points=30, seed=0):
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 1, n_points)
    latent = rng.normal(size=n_samples)
    return {
        "A": np.sin(2 * np.pi * t)[None, :] * (1 + 0.5 * latent[:, None])
             + 0.05 * rng.normal(size=(n_samples, n_points)),
        "B": 10 * np.cos(2 * np.pi * t)[None, :] * (1 + 0.5 * latent[:, None])
             + 0.5 * rng.normal(size=(n_samples, n_points)),
    }


def test_output_shapes():
    mats = _synthetic_curves()
    fit = fit_concat_mfpca(mats, n_components=5)
    assert fit["axes"] == ["A", "B"]
    assert fit["n_samples"] == 40
    assert fit["n_points"] == 30
    assert fit["scores"].shape == (40, 5)
    assert fit["components"].shape == (5, 60)
    assert fit["var_explained"].shape[0] == min(40, 60)


def test_variance_explained_sums_to_one():
    mats = _synthetic_curves()
    fit = fit_concat_mfpca(mats)
    assert np.isclose(fit["var_explained"].sum(), 1.0)


def test_single_shared_latent_factor_dominates_pc1():
    mats = _synthetic_curves()
    fit = fit_concat_mfpca(mats, n_components=1)
    assert fit["var_explained"][0] > 0.8


def test_axis_scale_normalizes_raw_amplitude():
    mats = _synthetic_curves()
    fit = fit_concat_mfpca(mats)
    # "B" has ~10x the raw amplitude of "A" -- its fitted scale should be
    # correspondingly ~10x smaller, since both get normalized to unit total
    # variance before concatenation.
    assert fit["scale"]["A"] / fit["scale"]["B"] == pytest.approx(10, rel=0.5)


def test_mismatched_shapes_raise():
    mats = {"A": np.zeros((10, 5)), "B": np.zeros((10, 6))}
    with pytest.raises(ValueError):
        fit_concat_mfpca(mats)


def test_eigenfunction_band_shape_and_symmetry():
    mats = _synthetic_curves()
    fit = fit_concat_mfpca(mats)
    mean, hi, lo = eigenfunction_band(fit, pc_index=0, axis="A", n_sd=2)
    assert mean.shape == (30,)
    # band should be symmetric around the mean curve
    assert np.allclose(hi - mean, mean - lo)
