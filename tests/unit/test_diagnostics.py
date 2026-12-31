# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import Any
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import pytest
from scipy.stats import wasserstein_distance
from ml_evaluation.evaluation import indices
from ml_evaluation.evaluation.diagnostics import (
    bias_index,
    calc_flat_pdf_xr,
    calc_histdata_xr,
    calc_pdf_metric_nparray,
    calc_pdf_metric_xr,
    calc_pdf_metrics_xr,
    crps_xr,
    mean_spread_skill_ratio,
    psd,
    ralsd,
    ratio_index,
    rmse_index,
)


@pytest.fixture
def test_datasets() -> tuple[xr.Dataset, xr.Dataset]:
    """
    Generate a pair of dummy datasets (x0, x1) for testing diagnostics.

    Parameters
    ----------
    None

    Returns
    -------
    tuple[xr.Dataset, xr.Dataset]
        Pair of reference and prediction datasets.
    """
    times = pd.date_range("2026-01-01", periods=5, freq="D")
    lats = [45.0, 46.0]
    lons = [10.0, 11.0]

    # Reference data
    data_x0 = np.array(
        [
            [[295.0, 296.0], [297.0, 298.0]],
            [[301.0, 302.0], [303.0, 304.0]],
            [[298.0, 299.0], [300.0, 301.0]],
            [[305.0, 306.0], [307.0, 308.0]],
            [[296.0, 297.0], [298.0, 299.0]],
        ]
    )

    # Prediction data (with a +1.0 bias everywhere)
    data_x1 = data_x0 + 1.0

    x0 = xr.Dataset(
        {"tasmax": (["time", "lat", "lon"], data_x0)},
        coords={"time": times, "lat": lats, "lon": lons},
    )
    x1 = xr.Dataset(
        {"tasmax": (["time", "lat", "lon"], data_x1)},
        coords={"time": times, "lat": lats, "lon": lons},
    )
    return x0, x1


def test_calc_pdf_metric_xr(test_datasets: tuple[xr.Dataset, xr.Dataset]) -> None:
    """
    Test PDF metric calculations (like Perkins Skill Score and FCSS).

    Parameters
    ----------
    test_datasets : tuple[xr.Dataset, xr.Dataset]
        Fixture providing the reference and prediction datasets.

    Returns
    -------
    None
    """
    x0, x1 = test_datasets

    # Test Perkins Skill Score (pss)
    pss_res = calc_pdf_metric_xr(
        x0,
        x1,
        var="tasmax",
        dim=("time",),
        typedistance="pss",
        nbins=10,
    )
    assert "tasmax" in pss_res
    assert pss_res["tasmax"].shape == (2, 2)  # lat, lon

    # Test Fractional Contribution Skill Score (fcss)
    fcss_res = calc_pdf_metric_xr(
        x0,
        x1,
        var="tasmax",
        dim=None,
        typedistance="fcss",
        nbins=10,
    )
    assert "tasmax" in fcss_res
    assert isinstance(fcss_res["tasmax"].values, np.ndarray)


@pytest.mark.parametrize(
    "metric, shape",
    [
        # non-square grid: mixed order used to raise a "Shape mismatch" error
        ("sal", (3, 6, 9)),
        ("fss", (3, 6, 9)),
        # single square field (no time): SAL used to silently compare the
        # prediction with its transpose
        ("sal", (8, 8)),
    ],
)
def test_pixelwise_metrics_ignore_dim_order(
    metric: str, shape: tuple[int, ...]
) -> None:
    """
    SAL and FSS give the same result whether the prediction is stored as
    (..., y, x) like the target, or as (..., x, y).
    """
    from ml_evaluation.evaluation.diagnostics import (
        compute_sal_xr,
        compute_sfss2D_xr,
    )

    rng = np.random.default_rng(seed=42)
    dims = ("time", "y", "x")[-len(shape) :]
    # precipitation-like fields (mm/day), non-symmetric so a transpose matters
    target = xr.DataArray(rng.gamma(0.5, 4.0, shape), dims=dims)
    prediction = xr.DataArray(rng.gamma(0.5, 4.0, shape), dims=dims)

    def run(pred: xr.DataArray):
        if metric == "sal":
            return compute_sal_xr(
                pred, target, "pr", eThreshFix=1.0, lat_name="y", lon_name="x"
            )
        return compute_sfss2D_xr(
            pred, target, "pr", 1.0, window=3, lat_name="y", lon_name="x"
        )

    same_order = run(prediction)
    mixed_order = run(prediction.transpose(..., "x", "y"))

    same_order = same_order if isinstance(same_order, tuple) else (same_order,)
    mixed_order = mixed_order if isinstance(mixed_order, tuple) else (mixed_order,)
    for expected, result in zip(same_order, mixed_order):
        xr.testing.assert_allclose(result.transpose(*expected.dims), expected)


@pytest.mark.parametrize(
    "field, fill",
    [("target", 0.0), ("prediction", 0.0), ("target", np.nan)],
)
def test_sal_empty_field_gives_nan(field: str, fill: float) -> None:
    """
    A field with no positive values (e.g. a dry day) used to crash the quantile
    thresholds; SAL is now NaN with zero objects for that field only.
    """
    from ml_evaluation.evaluation.diagnostics import compute_sal_xr

    rng = np.random.default_rng(seed=0)
    dims = ("time", "y", "x")
    target = xr.DataArray(rng.gamma(0.5, 4.0, (3, 20, 25)), dims=dims)
    prediction = xr.DataArray(rng.gamma(0.5, 4.0, (3, 20, 25)), dims=dims)
    kwargs: dict[str, Any] = dict(
        thr_quantile=0.95, thr_factor=1 / 15, minFac=0.0, lat_name="y", lon_name="x"
    )
    expected = compute_sal_xr(prediction, target, "pr", **kwargs)

    {"target": target, "prediction": prediction}[field][1] = fill
    result = compute_sal_xr(prediction, target, "pr", **kwargs)

    sal_s, *_, targ_num, pred_num = result
    assert np.isnan(sal_s["pr"][1])
    assert targ_num["pr"][1] == 0 and pred_num["pr"][1] == 0
    # The other time steps are unaffected
    for res, exp in zip(result, expected):
        xr.testing.assert_allclose(res.isel(time=[0, 2]), exp.isel(time=[0, 2]))


@pytest.mark.parametrize("typedistance", ["pss", "lhd", "jsd", "alhd"])
@pytest.mark.parametrize("dim", [("time",), ("time", "lat", "lon")])
@pytest.mark.parametrize("bin_target_only", [True, False])
@pytest.mark.parametrize("chunk_size", ["32MiB", "16KiB"])
def test_bivariate_pdf_metric_dask_matches_numpy(
    typedistance: str,
    dim: tuple[str, ...],
    bin_target_only: bool,
    chunk_size: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The dask path of calc_bivariate_pdf_metric_xr (chunk-wise, never loading
    the whole arrays) gives the same result as the in-memory numpy path,
    including an ensemble prediction, NaNs, a season filter and 2D
    coordinates. The small chunk_size splits the grid into many blocks.
    """
    import functools

    import ml_evaluation.evaluation.diagnostics as diag
    from ml_evaluation.evaluation.diagnostics import calc_bivariate_pdf_metric_xr

    monkeypatch.setattr(
        diag,
        "_calc_bivariate_pdf_metric_xr_dask",
        functools.partial(
            diag._calc_bivariate_pdf_metric_xr_dask, chunk_size=chunk_size
        ),
    )

    rng = np.random.default_rng(seed=0)
    times = pd.date_range("2000-01-01", periods=400, freq="D")

    def make(n_members: int | None) -> xr.Dataset:
        shape: tuple[int, ...] = (400, 13, 17)
        dims: tuple[str, ...] = ("time", "lat", "lon")
        coords = {"time": times, "lat": np.arange(13.0), "lon": np.arange(17.0)}
        if n_members is not None:
            shape = (n_members, *shape)
            dims = ("member", *dims)
            coords["member"] = np.arange(n_members)
        u = rng.normal(size=shape).astype("f4")
        v = (0.5 * u + rng.normal(size=shape)).astype("f4")
        u.flat[5] = np.nan
        ds = xr.Dataset({"u": (dims, u), "v": (dims, v)}, coords=coords)
        # float64 2D coordinates, as on a rotated grid: "auto" chunking would
        # split them differently from the float32 data
        lat2d, lon2d = np.meshgrid(np.arange(13.0), np.arange(17.0), indexing="ij")
        return ds.assign_coords(
            lat2d=(("lat", "lon"), lat2d), lon2d=(("lat", "lon"), lon2d)
        )

    x0, x1 = make(None), make(3)
    kwargs: dict[str, Any] = dict(
        var_x="u",
        var_y="v",
        dim=dim,
        season="DJF",
        member_name="member",
        nbins=20,
        bin_target_only=bin_target_only,
        typedistance=typedistance,
    )
    expected = calc_bivariate_pdf_metric_xr(x0, x1, **kwargs)
    result = calc_bivariate_pdf_metric_xr(
        x0.chunk({"time": 50, "lat": 5}), x1.chunk({"time": 70, "lon": 4}), **kwargs
    )
    xr.testing.assert_allclose(result.compute(), expected)


@pytest.mark.parametrize("bivariate", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_pdf_metric_xr_keeps_curvilinear_coords(bivariate: bool, chunked: bool) -> None:
    """2D lat(y, x)/lon(y, x) auxiliary coords survive the reduction over time."""
    from ml_evaluation.evaluation.diagnostics import calc_bivariate_pdf_metric_xr

    rng = np.random.default_rng(0)
    y, x = np.arange(4), np.arange(5)
    lat2d, lon2d = np.meshgrid(40.0 + y, -5.0 + 2 * x, indexing="ij")

    def make() -> xr.Dataset:
        ds = xr.Dataset(
            {v: (("time", "y", "x"), rng.normal(size=(60, 4, 5))) for v in ("u", "v")},
            coords={
                "time": pd.date_range("2000-01-01", periods=60),
                "y": y,
                "x": x,
                "lat": (("y", "x"), lat2d),
                "lon": (("y", "x"), lon2d),
                "time_bnd": ("time", np.arange(60)),  # depends on reduced dim
            },
        )
        return ds.chunk({"y": 2}) if chunked else ds

    x0, x1 = make(), make()
    if bivariate:
        res = calc_bivariate_pdf_metric_xr(
            x0, x1, var_x="u", var_y="v", dim="time", nbins=5, min_freq=1
        )
    else:
        res = calc_pdf_metric_xr(x0, x1, var="u", dim="time", nbins=10)

    assert set(res.coords) == {"y", "x", "lat", "lon"}
    np.testing.assert_array_equal(res["lat"].values, lat2d)
    np.testing.assert_array_equal(res["lon"].values, lon2d)
    assert res["lat"].dims == ("y", "x")


def test_calc_pdf_metric_nparray_wdh_all_nan_pixel() -> None:
    """All-NaN pixels (e.g. ocean mask) give NaN for 'wdh' instead of crashing."""
    rng = np.random.default_rng(0)
    arr0 = rng.normal(size=(200, 3, 4))
    arr1 = rng.normal(0.5, size=(200, 3, 4))
    arr0[:, 0, 0] = np.nan  # masked in both
    arr1[:, 0, 0] = np.nan
    arr1[:, 1, 1] = np.nan  # masked in prediction only

    res = calc_pdf_metric_nparray(arr0, arr1, typedistance="wdh", axis=0, nbins=20)

    assert isinstance(res, np.ndarray)
    assert res.shape == (3, 4)
    assert np.isnan(res[0, 0])
    assert np.isnan(res[1, 1])
    valid = np.ones((3, 4), dtype=bool)
    valid[0, 0] = valid[1, 1] = False
    assert np.all(np.isfinite(res[valid]))


@pytest.mark.parametrize("prediction_fill", [np.nan, 1e6])
def test_pdf_wdh_no_counts_gives_nan(prediction_fill: float) -> None:
    """
    'wdh' over all axes used to crash if an array had no values inside the bins,
    i.e. is fully missing or lies outside the target's range.
    """
    arr0 = np.random.default_rng(0).normal(size=(50, 3, 4))
    arr1 = np.full_like(arr0, prediction_fill)

    res = calc_pdf_metric_nparray(arr0, arr1, typedistance="wdh", axis=None, nbins=20)
    assert np.isnan(res)

    dims = ("time", "lat", "lon")
    x0, x1 = (xr.Dataset({"tas": (dims, a)}) for a in (arr0, arr1))
    assert np.isnan(calc_pdf_metric_xr(x0, x1, "tas", typedistance="wdh")["tas"])


@pytest.mark.parametrize("bin_target_only", [True, False])
def test_calc_pdf_metric_nparray_single_nan(bin_target_only: bool) -> None:
    """A single NaN is ignored, instead of making all bin edges NaN."""
    rng = np.random.default_rng(0)
    arr0 = rng.normal(size=200)
    arr1 = rng.normal(0.5, size=200)
    kwargs: dict[str, Any] = dict(
        axis=None, nbins=20, bin_target_only=bin_target_only, typedistance="pss"
    )
    expected = calc_pdf_metric_nparray(arr0, arr1, **kwargs)

    res = calc_pdf_metric_nparray(
        np.append(arr0, np.nan), np.append(arr1, np.nan), **kwargs
    )

    assert np.isfinite(res)
    np.testing.assert_allclose(res, expected)


@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize("bin_target_only", [True, False])
def test_calc_histdata_xr_single_nan(bin_target_only: bool, use_dask: bool) -> None:
    """Histograms and bin edges are those of the valid values only."""
    rng = np.random.default_rng(0)
    arr0 = rng.normal(size=200)
    arr1 = rng.normal(0.5, size=200)

    def ds(a: np.ndarray) -> xr.Dataset:
        out = xr.Dataset({"tas": ("time", a)})
        return out.chunk(time=50) if use_dask else out

    kwargs: dict[str, Any] = dict(nbins=20, bin_target_only=bin_target_only)
    expected = calc_histdata_xr(ds(arr0), ds(arr1), "tas", **kwargs)
    result = calc_histdata_xr(
        ds(np.append(arr0, np.nan)), ds(np.append(arr1, np.nan)), "tas", **kwargs
    )

    assert np.isfinite(result[2]["tas"]).all()
    for res, exp in zip(result, expected):
        xr.testing.assert_allclose(res, exp)


@pytest.mark.parametrize("min_fac", [None, 0.1, "min"])
def test_compute_sal_partly_masked_field(min_fac: Any) -> None:
    """Masked rows are ignored: same scores as for the field without them."""
    from ml_evaluation.evaluation.diagnostics import compute_sal

    rng = np.random.default_rng(0)
    target = rng.gamma(0.5, 4.0, (20, 25))
    prediction = rng.gamma(0.5, 4.0, (20, 25))
    expected, _, _ = compute_sal(prediction[4:], target[4:], minFac=min_fac)

    target[:4] = np.nan
    prediction[:4] = np.nan
    result, _, _ = compute_sal(prediction, target, minFac=min_fac)

    for name in ("sal_s", "sal_a", "sal_targ_num", "sal_pred_num"):
        assert np.isfinite(result[name])
        np.testing.assert_allclose(result[name], expected[name])
    # Distances are the same, but scaled by the diagonal of the whole field
    scale = np.hypot(16, 25) / np.hypot(20, 25)
    for name in ("sal_l", "sal_l1", "sal_l2"):
        assert np.isfinite(result[name])
        np.testing.assert_allclose(result[name], expected[name] * scale)


def test_wd_ignores_missing_values() -> None:
    """'wd' drops the NaNs of each array, on every code path, like 'wdh'."""
    rng = np.random.default_rng(0)
    arr0 = rng.normal(size=(50, 1, 3))
    arr1 = rng.normal(0.5, size=(50, 1, 3))
    arr0[:5, 0, 0] = np.nan  # gaps at different times in the two arrays
    arr1[10:12, 0, 0] = np.nan
    arr1[:, 0, 1] = np.nan  # fully masked in prediction only

    def valid(a: np.ndarray) -> np.ndarray:
        return a[~np.isnan(a)]

    expected = np.array(
        [
            [
                wasserstein_distance(arr0[5:, 0, 0], valid(arr1[:, 0, 0])),
                np.nan,
                wasserstein_distance(arr0[:, 0, 2], arr1[:, 0, 2]),
            ]
        ]
    )
    expected_flat = wasserstein_distance(valid(arr0), valid(arr1))

    res = calc_pdf_metric_nparray(arr0, arr1, typedistance="wd", axis=0)
    np.testing.assert_allclose(res, expected)
    res = calc_pdf_metric_nparray(arr0, arr1, typedistance="wd", axis=None)
    np.testing.assert_allclose(res, expected_flat)

    dims = ("time", "lat", "lon")
    x0, x1 = (xr.Dataset({"tas": (dims, a)}) for a in (arr0, arr1))
    field = calc_pdf_metric_xr(x0, x1, "tas", dim="time", typedistance="wd")
    np.testing.assert_allclose(field["tas"], expected)
    flat = calc_pdf_metric_xr(x0, x1, "tas", typedistance="wd")
    np.testing.assert_allclose(flat["tas"], expected_flat)


@pytest.mark.parametrize("masked", ["target", "prediction"])
def test_wd_all_missing_gives_nan(masked: str) -> None:
    """'wd' over all axes is NaN, without crashing, if an array is all NaN."""
    arr0 = np.random.default_rng(0).normal(size=(20, 2, 2))
    arr1 = arr0 + 1.0
    {"target": arr0, "prediction": arr1}[masked][:] = np.nan
    bins = np.linspace(-3, 3, 11)

    res = calc_pdf_metric_nparray(
        arr0, arr1, typedistance="wd", axis=None, bins_arr=bins
    )
    assert np.isnan(res)


def _dry_pixel_pair() -> tuple[xr.Dataset, xr.Dataset]:
    """x0/x1 pr pair: pixel (0, 0) is dry in x0 only, pixel (0, 1) in both."""
    times = pd.date_range("2000-01-01", periods=10, freq="D")
    x0 = np.full((10, 2, 2), 2e-5)
    x1 = np.full((10, 2, 2), 3e-5)
    x0[:, 0, :] = 0.0
    x1[:, 0, 1] = 0.0

    def ds(a: np.ndarray) -> xr.Dataset:
        return xr.Dataset(
            {"pr": (("time", "lat", "lon"), a)},
            coords={"time": times, "lat": [45.0, 46.0], "lon": [10.0, 11.0]},
        )

    return ds(x0), ds(x1)


@pytest.mark.parametrize(
    "fn, kwargs, expected",
    [
        (bias_index, {"relative": True}, 0.5),
        (ratio_index, {}, 1.5),
    ],
)
def test_division_by_zero_reference_gives_nan(fn, kwargs, expected) -> None:
    """A ~0 reference index gives NaN, never inf; small real values are kept."""
    x0, x1 = _dry_pixel_pair()
    out = fn(x0, x1, var="pr", index_fn=indices.mean, **kwargs)["pr"].values
    assert np.isnan(out[0]).all()  # x0 dry: x1 wet (was inf) and both dry
    np.testing.assert_allclose(out[1], expected)  # pr ~1e-5 must not be masked


# ---------------------------------------------------------------------------
# psd: dims resolved by name, common NaN mask, fill switch
# ---------------------------------------------------------------------------

_NT, _NM, _NY, _NX = 5, 3, 12, 16


@pytest.mark.parametrize("dim", [None, ("time", "lat", "lon")])
@pytest.mark.parametrize("error", ["rmse", "mae", "mse"])
def test_rmse_index_float32_all_dims_dask_matches_numpy(
    error: str, dim: tuple[str, ...] | None
) -> None:
    """
    Large float32 fields give the same score with and without Dask.

    A float32 running total drifts once it is much larger than the values
    added to it, so the array must be big (16 MiB) to expose the problem.
    """
    pytest.importorskip("dask")
    rng = np.random.default_rng(0)
    shape = (1024, 64, 64)
    dims = ("time", "lat", "lon")
    values0 = rng.normal(0.0, 8.0, shape).astype("float32")
    values1 = values0 + rng.normal(20.0, 8.0, shape).astype("float32")
    x0 = xr.Dataset({"tas": (dims, values0)})
    x1 = xr.Dataset({"tas": (dims, values1)})
    flags: dict[str, Any] = {} if error == "rmse" else {error: True}

    diff = values1.astype("float64") - values0
    expected = {
        "rmse": np.sqrt(np.mean(diff**2)),
        "mae": np.mean(np.abs(diff)),
        "mse": np.mean(diff**2),
    }[error]

    eager = rmse_index(x0, x1, var="tas", dim=dim, **flags)["tas"]
    lazy = rmse_index(
        x0.chunk(time=128), x1.chunk(time=128), var="tas", dim=dim, **flags
    )["tas"]
    assert lazy.chunks is not None  # still lazy
    np.testing.assert_allclose(eager, expected, rtol=1e-6)
    np.testing.assert_allclose(lazy, expected, rtol=1e-6)
    np.testing.assert_allclose(eager, lazy, rtol=1e-6)


def test_rmse_index_fields_keep_float32() -> None:
    """Averages that keep a dimension stay in the input precision."""
    values = np.ones((4, 3, 2), dtype="float32")
    x0 = xr.Dataset({"tas": (("time", "lat", "lon"), values)})
    assert rmse_index(x0, x0 + 1, var="tas", dim="time")["tas"].dtype == np.float32


def _psd_pair(seed: int = 0) -> tuple[xr.Dataset, xr.Dataset]:
    """x0 (time, lat, lon) and x1 (member, time, lat, lon) of random tas ~290 K."""
    rng = np.random.default_rng(seed)
    coords = {
        "time": pd.date_range("2000-01-01", periods=_NT, freq="D"),
        "lat": np.linspace(40.0, 51.0, _NY),
        "lon": np.linspace(0.0, 15.0, _NX),
    }
    x0 = xr.Dataset(
        {"tas": (("time", "lat", "lon"), 290 + rng.normal(size=(_NT, _NY, _NX)))},
        coords=coords,
    )
    x1 = xr.Dataset(
        {
            "tas": (
                ("member", "time", "lat", "lon"),
                290 + rng.normal(size=(_NM, _NT, _NY, _NX)),
            )
        },
        coords={**coords, "member": ["m0", "m1", "m2"]},
    )
    return x0, x1


def test_psd_x1_dim_order_does_not_matter() -> None:
    """(time, member, ...) used to average over member instead of time."""
    x0, x1 = _psd_pair()
    ref0, ref1 = psd(x0, x1, var="tas")
    out0, out1 = psd(x0, x1.transpose("time", "member", "lat", "lon"), var="tas")

    assert ref1["tas"].dims == ("member", "wavenumber")
    assert out1["tas"].dims == ("member", "wavenumber")
    assert list(out1["member"].values) == ["m0", "m1", "m2"]
    xr.testing.assert_allclose(out0, ref0)
    xr.testing.assert_allclose(out1, ref1)


def test_psd_member_matches_single_member_run() -> None:
    """Each member's spectrum is that member's own time mean."""
    x0, x1 = _psd_pair()
    _, ens = psd(x0, x1.transpose("time", "member", "lat", "lon"), var="tas")
    for k in range(_NM):
        _, single = psd(x0, x1.isel(member=k, drop=True), var="tas")
        np.testing.assert_allclose(ens["tas"].isel(member=k), single["tas"])


def test_psd_time_not_third_from_last() -> None:
    """x0 as (lat, lon, time) gives the same spectrum as (time, lat, lon)."""
    x0, x1 = _psd_pair()
    ref0, _ = psd(x0, x1, var="tas")
    out0, _ = psd(x0.transpose("lat", "lon", "time"), x1, var="tas")
    xr.testing.assert_allclose(out0, ref0)


def test_psd_member_dim_with_other_name_keeps_coords() -> None:
    """Coords of a member dim not called "member" are carried (used to KeyError)."""
    x0, x1 = _psd_pair()
    x1 = x1.rename(member="realization")
    _, out1 = psd(x0, x1, var="tas")
    assert out1["tas"].dims == ("realization", "wavenumber")
    assert list(out1["realization"].values) == ["m0", "m1", "m2"]


def test_psd_missing_time_dim_raises() -> None:
    x0, x1 = _psd_pair()
    with pytest.raises(ValueError, match="Time dim"):
        psd(x0, x1, var="tas", time_dim="valid_time")


def test_psd_dask_matches_numpy() -> None:
    pytest.importorskip("dask")
    x0, x1 = _psd_pair()
    x1 = x1.transpose("time", "member", "lat", "lon")
    x1.tas.values[:, :, :3, :4] = np.nan  # exercise the mask on the lazy path
    ref0, ref1 = psd(x0, x1, var="tas")
    out0, out1 = psd(x0.chunk(time=2), x1.chunk(time=2, member=1), var="tas")
    assert out1["tas"].chunks is not None  # still lazy
    xr.testing.assert_allclose(out0.compute(), ref0)
    xr.testing.assert_allclose(out1.compute(), ref1)


def _smooth_tas_with_land(nan_in: str) -> tuple[xr.Dataset, xr.Dataset]:
    """Smooth tas ~290 K (+-1 K wave); a block NaN in x0, x1 or both."""
    x0, x1 = _psd_pair()
    yy, xx = np.meshgrid(np.arange(_NY), np.arange(_NX), indexing="ij")
    field = 290 + np.cos(2 * np.pi * xx / _NX) * np.cos(2 * np.pi * yy / _NY)
    x0["tas"].values[:] = field
    x1["tas"].values[:] = field
    for name, ds in (("x0", x0), ("x1", x1)):
        if nan_in in (name, "both"):
            ds["tas"].values[..., 4:9, 5:11] = np.nan
    return x0, x1


def test_psd_mean_fill_avoids_coastal_cliff() -> None:
    """Zero fill puts ~290 K steps at the mask edge; mean fill does not."""
    x0, x1 = _smooth_tas_with_land("both")
    mean0, _ = psd(x0, x1, var="tas", fill="mean")
    zero0, _ = psd(x0, x1, var="tas", fill="zero")
    clean0, _ = psd(*_smooth_tas_with_land("none"), var="tas")

    high = slice(3, None)  # well above the k=1 wave
    hi_mean = float(mean0["tas"].isel(wavenumber=high).sum())
    hi_zero = float(zero0["tas"].isel(wavenumber=high).sum())
    hi_clean = float(clean0["tas"].isel(wavenumber=high).sum())
    assert hi_mean < 1e-3 * hi_zero
    # The residual step (field minus its mean, <= ~2 K) stays small too
    assert hi_mean < 10.0 + 10 * hi_clean


@pytest.mark.parametrize("nan_in", ["x0", "x1"])
def test_psd_nan_in_one_dataset_masked_in_both(nan_in: str) -> None:
    """Identical data with NaN in only one dataset gives identical spectra."""
    x0, x1 = _smooth_tas_with_land(nan_in)
    psd_x0, psd_x1 = psd(x0, x1, var="tas")
    both0, both1 = psd(*_smooth_tas_with_land("both"), var="tas")
    for k in range(_NM):
        np.testing.assert_allclose(psd_x1["tas"].isel(member=k), psd_x0["tas"])
    xr.testing.assert_allclose(psd_x0, both0)
    xr.testing.assert_allclose(psd_x1, both1)
    np.testing.assert_allclose(ralsd(psd_x0, psd_x1, "tas")["tas"], 0.0, atol=1e-9)


def test_psd_fill_raise() -> None:
    x0, x1 = _psd_pair()
    psd(x0, x1, var="tas", fill="raise")  # no NaN: fine
    x1["tas"].values[1, 2, 3, 4] = np.nan
    with pytest.raises(ValueError, match="fill='raise'"):
        psd(x0, x1, var="tas", fill="raise")


def test_psd_fill_invalid_and_all_masked() -> None:
    x0, x1 = _psd_pair()
    with pytest.raises(ValueError, match="fill must be one of"):
        psd(x0, x1, var="tas", fill="nearest")  # type: ignore[arg-type]
    x0["tas"].values[:] = np.nan
    with pytest.raises(ValueError, match="Every grid point"):
        psd(x0, x1, var="tas")


# ---------------------------------------------------------------------------
# psd method="wavenumber": true-wavenumber binning, min(ny, nx) cutoff
# ---------------------------------------------------------------------------


def _wave_ds(
    ny: int,
    nx: int,
    cy: int = 0,
    cx: int = 0,
    dims: tuple[str, str] = ("y", "x"),
    coords: dict[str, Any] | None = None,
    nt: int = 2,
) -> xr.Dataset:
    """Plane wave with ``cy`` cycles along y and ``cx`` along x, over time."""
    yy, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    field = np.cos(2 * np.pi * (cy * yy / ny + cx * xx / nx))
    data = np.broadcast_to(field, (nt, ny, nx)).copy()
    return xr.Dataset(
        {"v": (("time", *dims), data)},
        coords={
            "time": pd.date_range("2000-01-01", periods=nt, freq="D"),
            **(coords or {}),
        },
    )


def _km_coords(ny: int, nx: int, dy: float, dx: float) -> dict[str, Any]:
    return {
        "y": ("y", np.arange(ny) * dy, {"units": "km"}),
        "x": ("x", np.arange(nx) * dx, {"units": "km"}),
    }


def _peak_bin(ds: xr.Dataset) -> int:
    return int(ds["v"].argmax("wavenumber"))


def test_psd_default_method_is_cordex() -> None:
    x0, x1 = _psd_pair()
    ref0, ref1 = psd(x0, x1, var="tas")
    out0, out1 = psd(x0, x1, var="tas", method="cordex")
    xr.testing.assert_identical(out0, ref0)
    xr.testing.assert_identical(out1, ref1)
    assert "wavenumber" not in out0.coords


@pytest.mark.parametrize("ny, nx", [(32, 32), (31, 31), (40, 100), (100, 40), (21, 50)])
def test_psd_wavenumber_cutoff_uses_min_side(ny: int, nx: int) -> None:
    ds = _wave_ds(ny, nx, cx=1, coords=_km_coords(ny, nx, 1.0, 1.0))
    out, _ = psd(ds, ds, var="v", method="wavenumber")
    assert out.sizes["wavenumber"] == min(ny, nx) // 2 + 1
    full, _ = psd(ds, ds, var="v", method="wavenumber", cutoff=False)
    assert full.sizes["wavenumber"] > out.sizes["wavenumber"]


@pytest.mark.parametrize("ny, nx", [(40, 40), (40, 100), (100, 40)])
def test_psd_wavenumber_rectangular_grid_is_isotropic(ny: int, nx: int) -> None:
    """The same physical scale along y or x peaks in the same bin."""
    coords = _km_coords(ny, nx, 1.0, 1.0)
    wavelength = 10.0  # km, i.e. n / 10 cycles across each side
    along_x = _wave_ds(ny, nx, cx=nx // 10, coords=coords)
    along_y = _wave_ds(ny, nx, cy=ny // 10, coords=coords)
    px, _ = psd(along_x, along_x, var="v", method="wavenumber")
    py, _ = psd(along_y, along_y, var="v", method="wavenumber")
    assert _peak_bin(px) == _peak_bin(py)
    peak_k = float(px["wavenumber"][_peak_bin(px)])
    np.testing.assert_allclose(1.0 / peak_k, wavelength)
    assert px["wavenumber"].attrs["units"] == "cycles per km"
    assert px["wavelength"].attrs["units"] == "km"


def test_psd_cordex_rectangular_grid_is_not_isotropic() -> None:
    """Documents why "wavenumber" exists: CORDEX bins by pixel distance."""
    ny, nx = 40, 100
    along_x = _wave_ds(ny, nx, cx=10)
    along_y = _wave_ds(ny, nx, cy=4)
    px, _ = psd(along_x, along_x, var="v")
    py, _ = psd(along_y, along_y, var="v")
    assert _peak_bin(px) != _peak_bin(py)


def test_psd_wavenumber_uses_physical_spacing() -> None:
    """Cells 2 km x 5 km: 20 km waves along y and x share a bin."""
    ny, nx = 60, 24  # 120 km x 120 km
    coords = _km_coords(ny, nx, 2.0, 5.0)
    along_y = _wave_ds(ny, nx, cy=6, coords=coords)
    along_x = _wave_ds(ny, nx, cx=6, coords=coords)
    py, _ = psd(along_y, along_y, var="v", method="wavenumber")
    px, _ = psd(along_x, along_x, var="v", method="wavenumber")
    assert _peak_bin(py) == _peak_bin(px) == 6
    np.testing.assert_allclose(float(py["wavelength"][6]), 20.0)
    # Nyquist of the coarser (5 km) axis: 1 / 10 km -> 12 bins of 1/120 km
    assert py.sizes["wavenumber"] == 13


def test_psd_wavenumber_metres_and_explicit_spacing_agree() -> None:
    ny, nx = 30, 40
    km = _wave_ds(ny, nx, cx=8, coords=_km_coords(ny, nx, 12.5, 12.5))
    m = km.assign_coords(
        y=("y", km["y"].values * 1000, {"units": "m"}),
        x=("x", km["x"].values * 1000, {"units": "m"}),
    )
    bare = km.drop_vars(["y", "x"])
    out_km, _ = psd(km, km, var="v", method="wavenumber")
    out_m, _ = psd(m, m, var="v", method="wavenumber")
    out_sp, _ = psd(bare, bare, var="v", method="wavenumber", spacing=(12.5, 12.5))
    xr.testing.assert_allclose(out_m, out_km)
    xr.testing.assert_allclose(out_sp, out_km)


def test_psd_wavenumber_latlon_degrees() -> None:
    """dy = R dlat, dx = R dlon <cos(lat)>, so 1 x 1 degree cells are not square."""
    ny, nx = 10, 20
    lat = np.linspace(44.0, 46.25, ny)  # 0.25 deg, small range: no warning
    lon = np.linspace(5.0, 9.75, nx)
    ds = _wave_ds(ny, nx, cx=5, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out, _ = psd(ds, ds, var="v", method="wavenumber")
    dy = 6371.0 * np.deg2rad(0.25)
    dx = dy * np.cos(np.deg2rad(lat)).mean()
    dk = max(1 / (ny * dy), 1 / (nx * dx))
    np.testing.assert_allclose(
        out["wavenumber"].values, np.arange(out.sizes["wavenumber"]) * dk
    )
    assert (
        out.sizes["wavenumber"]
        == int(np.floor(min(1 / (2 * dy), 1 / (2 * dx)) / dk)) + 1
    )
    # 5 cycles over 20 x-cells = wavelength 4 dx
    np.testing.assert_allclose(
        float(out["wavenumber"][_peak_bin(out)]), 1 / (4 * dx), rtol=0.5 * dk * 4 * dx
    )


def test_psd_wavenumber_warns_when_dx_varies_with_latitude() -> None:
    ny, nx = 15, 20
    lat = np.linspace(35.0, 70.0, ny)  # cos(lat) 0.82 -> 0.34
    lon = np.linspace(-10.0, 30.0, nx)
    ds = _wave_ds(ny, nx, cx=2, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    with pytest.warns(UserWarning, match="varies by"):
        psd(ds, ds, var="v", method="wavenumber")


def test_psd_wavenumber_rotated_pole_and_2d_aux_coords() -> None:
    """rlat/rlon in degrees; y/x with only 2-D lat/lon uses neighbour distances."""
    ny, nx = 12, 16
    rlat = np.arange(ny) * 0.11 - 0.6
    rlon = np.arange(nx) * 0.11 - 0.8
    rot = _wave_ds(
        ny, nx, cx=4, dims=("rlat", "rlon"), coords={"rlat": rlat, "rlon": rlon}
    )
    out_rot, _ = psd(rot, rot, var="v", method="wavenumber")
    d = 6371.0 * np.deg2rad(0.11)
    assert out_rot["wavenumber"].attrs["units"] == "cycles per km"
    np.testing.assert_allclose(float(out_rot["wavenumber"][1]), 1 / (ny * d), rtol=1e-3)

    lat2d, lon2d = np.meshgrid(
        45 + np.arange(ny) * 0.1, 10 + np.arange(nx) * 0.1, indexing="ij"
    )
    aux = _wave_ds(
        ny,
        nx,
        cx=4,
        coords={"lat": (("y", "x"), lat2d), "lon": (("y", "x"), lon2d)},
    )
    out_aux, _ = psd(aux, aux, var="v", method="wavenumber")
    dy = 6371.0 * np.deg2rad(0.1)
    dx = dy * np.cos(np.deg2rad(lat2d)).mean()  # shorter side: 16 dx < 12 dy
    dk = max(1 / (ny * dy), 1 / (nx * dx))
    np.testing.assert_allclose(float(out_aux["wavenumber"][1]), dk, rtol=1e-3)


def test_psd_wavenumber_without_coords_warns_and_uses_grid_cells() -> None:
    ds = _wave_ds(16, 16, cx=4)
    with pytest.warns(UserWarning, match="No grid spacing"):
        out, _ = psd(ds, ds, var="v", method="wavenumber")
    assert out["wavenumber"].attrs["units"] == "cycles per grid cell"
    assert _peak_bin(out) == 4


def test_psd_wavenumber_ensemble_dask_and_ralsd() -> None:
    pytest.importorskip("dask")
    x0, x1 = _psd_pair()
    x1 = x1.transpose("time", "member", "lat", "lon")
    ref0, ref1 = psd(x0, x1, var="tas", method="wavenumber")
    out0, out1 = psd(x0.chunk(time=2), x1.chunk(time=2), var="tas", method="wavenumber")
    xr.testing.assert_allclose(out0.compute(), ref0)
    xr.testing.assert_allclose(out1.compute(), ref1)
    assert ref1["tas"].dims == ("member", "wavenumber")
    assert ralsd(ref0, ref1, "tas")["tas"].dims == ("member",)


def test_psd_method_and_spacing_validation() -> None:
    x0, x1 = _psd_pair()
    with pytest.raises(ValueError, match="method must be one of"):
        psd(x0, x1, var="tas", method="fourier")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="only used with method='wavenumber'"):
        psd(x0, x1, var="tas", spacing=(1.0, 1.0))
    with pytest.raises(ValueError, match="spacing must be positive"):
        psd(x0, x1, var="tas", method="wavenumber", spacing=(0.0, 1.0))


def test_regular_spacing_rejects_nan_step() -> None:
    """A NaN median step raises instead of flowing into the PSD dx/dy."""
    from ml_evaluation.evaluation.diagnostics import _regular_spacing

    with pytest.raises(ValueError, match="zero spacing"):
        _regular_spacing(np.array([0.0, np.nan, np.nan, 3.0]), "x")


@pytest.mark.parametrize("min_fac", [np.float32(0.5), np.int64(0), 0.5])
def test_sal_thresholds_mask_numpy_min_fac(min_fac: Any) -> None:
    """NumPy scalars mask small values exactly like the equal Python number."""
    from ml_evaluation.evaluation.diagnostics import _resolve_sal_thresholds

    rng = np.random.default_rng(0)
    target, prediction = rng.random((8, 8)), rng.random((8, 8))
    args = (target, prediction, None, None, None, None)
    expected = _resolve_sal_thresholds(*args, float(min_fac))
    assert _resolve_sal_thresholds(*args, min_fac) == pytest.approx(expected)
    if float(min_fac) > 0:
        assert expected != pytest.approx(_resolve_sal_thresholds(*args, None))


def test_sal_thresholds_reject_unsupported_min_fac() -> None:
    """An unsupported minFac type raises instead of silently skipping the mask."""
    from ml_evaluation.evaluation.diagnostics import _resolve_sal_thresholds

    field = np.ones((4, 4))
    with pytest.raises(TypeError, match="minFac"):
        _resolve_sal_thresholds(field, field, None, None, None, None, [0.1])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# temporal_coherence
# ---------------------------------------------------------------------------


def _coherence_pair(
    ntime: int = 200, nmem: int = 3, ny: int = 4, nx: int = 5
) -> tuple[xr.Dataset, xr.Dataset]:
    """x0 (time, lat, lon) and a partly coherent x1 (member, time, lat, lon)."""
    rng = np.random.default_rng(0)
    time = pd.date_range("2000-01-01", periods=ntime, freq="D")
    coords = {"time": time, "lat": np.linspace(40, 50, ny), "lon": np.arange(nx)}
    a = rng.standard_normal((ntime, ny, nx))
    a[:, 0, 0] = np.nan  # missing point
    a[:, 0, 1] = 3.0  # constant (zero-power) point
    b = 0.7 * a[None] + rng.standard_normal((nmem, ntime, ny, nx))
    x0 = xr.Dataset({"pr": (("time", "lat", "lon"), a)}, coords=coords)
    x1 = xr.Dataset(
        {"pr": (("member", "time", "lat", "lon"), b)},
        coords={**coords, "member": [f"m{i}" for i in range(nmem)]},
    )
    return x0, x1


@pytest.mark.parametrize("detrend", ["constant", "linear", False])
@pytest.mark.parametrize("nperseg,noverlap", [(32, None), (50, 10), (31, 0)])
def test_temporal_coherence_matches_scipy(
    detrend: str | bool, nperseg: int, noverlap: int | None
) -> None:
    """Per-point coherence equals scipy.signal.coherence on every series."""
    from scipy.signal import coherence

    from ml_evaluation.evaluation.diagnostics import temporal_coherence

    x0, x1 = _coherence_pair()
    out = temporal_coherence(
        x0,
        x1,
        var="pr",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=detrend,
        fs=2.0,
        aggregate=False,
    )["pr"]
    assert out.dims == ("member", "lat", "lon", "frequency")

    a = x0["pr"].transpose("lat", "lon", "time").values[None]
    b = x1["pr"].transpose("member", "lat", "lon", "time").values
    a = np.broadcast_to(a, b.shape)
    if detrend == "linear":  # scipy.signal.detrend raises on NaN
        a, b = np.nan_to_num(a), np.nan_to_num(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        f, ref = coherence(
            a, b, fs=2.0, nperseg=nperseg, noverlap=noverlap, detrend=detrend
        )
    np.testing.assert_allclose(out["frequency"].values, f)
    # Compare away from the missing point (scipy's linear detrend can't take
    # NaN) and, unless mean-removed, the constant point (its spectrum is pure
    # rounding noise there: 0/0 vs tiny/tiny depends on the FFT).
    keep = np.ones(out.shape[1:3], dtype=bool)
    keep[0, 0] = False
    keep[0, 1] = detrend == "constant"
    np.testing.assert_allclose(
        out.values[:, keep], np.clip(ref, 0, 1)[:, keep], atol=1e-12
    )
    assert np.isnan(out.values[:, 0, 0]).all()  # missing point
    if detrend == "constant":
        assert np.isnan(out.values[:, 0, 1]).all()  # zero-power point


@pytest.mark.parametrize("aggregate", [False, True])
def test_temporal_coherence_dask_matches_numpy(aggregate: bool) -> None:
    """The lazy path (time chunked on input) matches the in-memory one."""
    pytest.importorskip("dask")
    from ml_evaluation.evaluation.diagnostics import temporal_coherence

    x0, x1 = _coherence_pair()
    kw: dict[str, Any] = dict(var="pr", nperseg=40, aggregate=aggregate)
    ref = temporal_coherence(x0, x1, **kw)
    out = temporal_coherence(
        x0.chunk(time=30, lat=2), x1.chunk(time=50, member=1, lon=2), **kw
    )
    assert out["pr"].chunks is not None  # still lazy
    xr.testing.assert_allclose(out.compute(), ref)


def test_temporal_coherence_paired_members_dask() -> None:
    """x0 and x1 sharing a member dim are paired, also on the lazy path."""
    pytest.importorskip("dask")
    from ml_evaluation.evaluation.diagnostics import temporal_coherence

    x0, x1 = _coherence_pair()
    x0 = x1.isel(member=[2, 0, 1]).assign_coords(member=x1["member"])
    ref = temporal_coherence(x0, x1, var="pr", nperseg=40, aggregate=False)
    out = temporal_coherence(
        x0.chunk(time=25),
        x1.chunk(member=1, lat=3),
        var="pr",
        nperseg=40,
        aggregate=False,
    )
    xr.testing.assert_allclose(out.compute(), ref)


def test_temporal_coherence_dask_2d_latlon_coords() -> None:
    """2-D lat/lon coords chunked differently from the data are accepted."""
    dask = pytest.importorskip("dask")
    from ml_evaluation.evaluation.diagnostics import temporal_coherence

    x0, x1 = _coherence_pair(ntime=400, nmem=1, ny=64, nx=64)
    x1 = x1.isel(member=0, drop=True)
    # Rotated-pole layout: 1-D rlat/rlon dims with 2-D lat/lon coordinates
    lat2d, lon2d = np.meshgrid(x0["lat"].values, x0["lon"].values, indexing="ij")
    x0, x1 = (
        ds.rename(lat="rlat", lon="rlon").assign_coords(
            lat=(("rlat", "rlon"), lat2d), lon=(("rlat", "rlon"), lon2d)
        )
        for ds in (x0, x1)
    )
    kw: dict[str, Any] = dict(var="pr", nperseg=40, aggregate=False)
    ref = temporal_coherence(x0, x1, **kw)
    with dask.config.set({"array.chunk-size": "1MiB"}):
        # "auto" splits the data but leaves the small 2-D coords whole
        x0, x1 = x0.chunk("auto"), x1.chunk("auto")
        with pytest.raises(ValueError, match="inconsistent chunks"):
            _ = x1["pr"].chunksizes
        out = temporal_coherence(x0, x1, **kw)
    xr.testing.assert_allclose(out.compute(), ref)


def test_chunk_for_welch_layout() -> None:
    """Time and member are single chunks; x0 reuses x1's spatial chunks."""
    dask = pytest.importorskip("dask")
    from ml_evaluation.evaluation.diagnostics import _chunk_for_welch

    x0, x1 = _coherence_pair(ntime=400, nmem=4, ny=64, nx=64)
    with dask.config.set({"array.chunk-size": "8MiB"}):
        a, b = _chunk_for_welch(
            x0["pr"].chunk(time=10), x1["pr"].chunk(time=10), "time", {"member"}
        )
    assert len(a.chunksizes["time"]) == 1
    assert len(b.chunksizes["time"]) == 1
    assert len(b.chunksizes["member"]) == 1
    for d in ("lat", "lon"):
        assert a.chunksizes[d] == b.chunksizes[d]
    # Chunk budget is a fraction of array.chunk-size (8 MiB / 8 = 1 MiB)
    assert b.data.chunksize and np.prod(b.data.chunksize) * 8 <= 1 << 20


# ---------------------------------------------------------------------------
# temporal_psd
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("detrend", ["constant", "linear", False])
@pytest.mark.parametrize(
    "nperseg,noverlap,window",
    [(32, None, "hann"), (51, 10, "hamming"), (300, 0, "boxcar")],
)
def test_temporal_psd_matches_scipy(
    detrend: str | bool, nperseg: int, noverlap: int | None, window: str
) -> None:
    """Per-point spectra equal scipy.signal.welch (odd/even nperseg, clipping)."""
    from scipy.signal import welch

    from ml_evaluation.evaluation.diagnostics import temporal_psd

    x0, x1 = _coherence_pair()
    kw: dict[str, Any] = dict(
        nperseg=nperseg, noverlap=noverlap, window=window, detrend=detrend
    )
    ctx = (
        pytest.warns(UserWarning, match="nperseg")
        if nperseg > x0.sizes["time"]
        else warnings.catch_warnings()
    )
    with ctx:
        out0, out1 = temporal_psd(x0, x1, var="pr", fs=2.0, spatial_mean=False, **kw)
    for out, ds in ((out0, x0), (out1, x1)):
        da = out["pr"]
        assert da.dims[-1] == "frequency"
        arr = ds["pr"].transpose(*da.dims[:-1], "time").values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f, ref = welch(np.nan_to_num(arr), fs=2.0, **kw)
        np.testing.assert_allclose(da["frequency"].values, f)
        keep = np.ones(da.shape[:-1], dtype=bool)
        keep[..., 0, 0] = False  # missing point (scipy linear detrend can't take NaN)
        np.testing.assert_allclose(da.values[keep], ref[keep], rtol=1e-10, atol=1e-14)
        assert np.isnan(da.values[..., 0, 0, :]).all()


@pytest.mark.parametrize("spatial_mean", [False, True])
@pytest.mark.parametrize("norm_psd", [False, True])
def test_temporal_psd_dask_matches_numpy(spatial_mean: bool, norm_psd: bool) -> None:
    """The lazy path (time chunked on input) matches the in-memory one."""
    pytest.importorskip("dask")
    from ml_evaluation.evaluation.diagnostics import temporal_psd

    x0, x1 = _coherence_pair()
    kw: dict[str, Any] = dict(
        var="pr", nperseg=40, spatial_mean=spatial_mean, norm_psd=norm_psd
    )
    ref0, ref1 = temporal_psd(x0, x1, **kw)
    out0, out1 = temporal_psd(
        x0.chunk(time=30, lat=2), x1.chunk(time=50, member=1), **kw
    )
    assert out1["pr"].chunks is not None  # still lazy
    xr.testing.assert_allclose(out0.compute(), ref0)
    xr.testing.assert_allclose(out1.compute(), ref1)


def test_welch_chunk_layout() -> None:
    """Whole dims are single chunks; others fit array.chunk-size // mem_factor."""
    dask = pytest.importorskip("dask")
    from ml_evaluation.evaluation.diagnostics import _welch_chunk

    _, x1 = _coherence_pair(ntime=400, nmem=4, ny=64, nx=64)
    with dask.config.set({"array.chunk-size": "16MiB"}):
        out = _welch_chunk(x1["pr"].chunk(time=10), {"time"}, mem_factor=4)
    assert len(out.chunksizes["time"]) == 1
    assert np.prod(out.data.chunksize) * 8 <= 4 << 20


def _crps_pair(
    nmem: int = 6, dtype: type[np.floating] = np.float64
) -> tuple[xr.Dataset, xr.Dataset]:
    """Reference and ensemble prediction of random temperature-like values."""
    rng = np.random.default_rng(0)
    dims = ("member", "time", "lat", "lon")
    coords = {"time": pd.date_range("2000-01-01", periods=8, freq="D")}
    y = rng.normal(280.0, 5.0, size=(8, 3, 4)).astype(dtype)
    x = rng.normal(280.0, 5.0, size=(nmem, 8, 3, 4)).astype(dtype)
    return (
        xr.Dataset({"tas": (dims[1:], y)}, coords=coords),
        xr.Dataset({"tas": (dims, x)}, coords=coords),
    )


def _crps_pairwise(y: np.ndarray, x: np.ndarray, fair: bool) -> np.ndarray:
    """CRPS from its definition, looping over the valid members of each point."""
    out = np.full(y.shape, np.nan)
    for idx in np.ndindex(y.shape):
        ens = x[(slice(None), *idx)]
        ens = ens[~np.isnan(ens)]
        m = ens.size
        if m == 0:
            continue
        npairs = m * (m - 1) if fair and m > 1 else m * m
        pairs = np.abs(ens[:, None] - ens[None, :]).sum() / npairs
        out[idx] = np.abs(ens - y[idx]).mean() - 0.5 * pairs
    return out


@pytest.mark.parametrize("fair_est", [True, False])
@pytest.mark.parametrize("nmem", [1, 2, 7])
def test_crps_matches_pairwise_definition(nmem: int, fair_est: bool) -> None:
    """The sorted form of the spread equals the explicit pairwise one."""
    x0, x1 = _crps_pair(nmem)
    out = crps_xr(x0, x1, "tas", fair_est=fair_est)["tas"]
    ref = _crps_pairwise(x0["tas"].values, x1["tas"].values, fair_est)
    assert out.dims == x0["tas"].dims
    np.testing.assert_allclose(out.values, ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("fair_est", [True, False])
def test_crps_ignores_nan_members(fair_est: bool) -> None:
    """The member count is taken per point, down to one and zero valid members."""
    x0, x1 = _crps_pair(6)
    x = x1["tas"].values
    x[4:, 0] = np.nan  # two members missing
    x[[0, 3], 1, 0] = np.nan  # missing members need not be the last ones
    x[1:, 2, 0, 0] = np.nan  # one valid member
    x[:, 3, 0, 0] = np.nan  # no valid member

    out = crps_xr(x0, x1, "tas", fair_est=fair_est)["tas"]
    ref = _crps_pairwise(x0["tas"].values, x, fair_est)
    np.testing.assert_allclose(out.values, ref, rtol=1e-10, atol=1e-12)
    assert np.isnan(out.values[3, 0, 0])
    assert np.isnan(out.values).sum() == 1

    # Same score as dropping the missing members altogether
    dropped = crps_xr(x0, x1.isel(member=slice(0, 4)), "tas", fair_est=fair_est)
    np.testing.assert_allclose(out.values[0], dropped["tas"].values[0], rtol=1e-10)


def test_crps_dask_matches_numpy() -> None:
    """Members split over chunks give the in-memory result, lazily."""
    pytest.importorskip("dask")
    x0, x1 = _crps_pair(6)
    x1["tas"][2, 0] = np.nan
    ref = crps_xr(x0, x1, "tas", dim="time")
    out = crps_xr(x0.chunk(time=3), x1.chunk(member=2, time=5), "tas", dim="time")
    assert out["tas"].chunks is not None  # still lazy
    xr.testing.assert_allclose(out.compute(), ref, rtol=1e-10)


def test_crps_float32() -> None:
    """Single precision input keeps its dtype and stays accurate."""
    x0, x1 = _crps_pair(20, dtype=np.float32)
    out = crps_xr(x0, x1, "tas")["tas"]
    ref = _crps_pairwise(
        x0["tas"].values.astype(float), x1["tas"].values.astype(float), True
    )
    assert out.dtype == np.float32
    np.testing.assert_allclose(out.values, ref, atol=1e-4)


def test_crps_requires_member_dim() -> None:
    """Without an ensemble dimension the CRPS is undefined."""
    x0, x1 = _crps_pair(2)
    with pytest.raises(ValueError, match="member dimension"):
        crps_xr(x0, x1.isel(member=0), "tas")


_ALL_DISTANCES = ("wd", "wdh", "fcss", "pss", "lhd", "jsd", "alhd")


def _pdf_pair(chunked: bool) -> tuple[xr.Dataset, xr.Dataset]:
    """Target and 3-member prediction, with a NaN point in both."""
    rng = np.random.default_rng(0)
    a0 = rng.gamma(0.6, 5.0, (400, 3, 4)).astype("f4")
    a1 = rng.gamma(0.7, 5.0, (3, 400, 3, 4)).astype("f4")
    a0[:, 0, 0] = a1[:, :, 0, 0] = np.nan
    time = pd.date_range("2000-01-01", periods=400)
    dims = ("time", "lat", "lon")
    x0 = xr.Dataset({"pr": (dims, a0)}, coords={"time": time})
    x1 = xr.Dataset({"pr": (("member", *dims), a1)}, coords={"time": time})
    if chunked:
        return x0.chunk(time=90, lat=2), x1.chunk(time=150, member=1)
    return x0, x1


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("dim", [("time",), ("time", "lat", "lon", "member")])
@pytest.mark.filterwarnings("ignore")
def test_calc_pdf_metrics_xr_matches_single_metrics(
    dim: tuple[str, ...], chunked: bool
) -> None:
    """One shared-histogram call equals one call per metric, NumPy or Dask."""
    x0, x1 = _pdf_pair(chunked)
    kw: dict[str, Any] = dict(
        var="pr", dim=dim, season="DJF", member_name="member", nbins=15, min_freq=2
    )
    names = _ALL_DISTANCES if len(dim) == 1 else _ALL_DISTANCES[1:]
    result = calc_pdf_metrics_xr(x0, x1, typedistances=names, **kw)
    x0_np, x1_np = _pdf_pair(False)
    assert list(result) == list(names)
    for name in names:
        expected = calc_pdf_metric_xr(x0_np, x1_np, typedistance=name, **kw)
        xr.testing.assert_allclose(result[name].compute(), expected)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("dim", [("time", "lat", "lon"), None])
def test_calc_flat_pdf_xr_matches_separate_calls(
    dim: tuple[str, ...] | None, chunked: bool
) -> None:
    """One-pass scores (per member, or pooled) and histograms equal separate calls."""
    x0, x1 = _pdf_pair(chunked)
    names = _ALL_DISTANCES[1:]
    kw: dict[str, Any] = dict(var="pr", season="DJF", nbins=15)
    metrics, hist = calc_flat_pdf_xr(
        x0, x1, typedistances=names, dim=dim, member_name="member", **kw
    )
    for name in names:
        expected = calc_pdf_metric_xr(
            x0, x1, typedistance=name, dim=dim, member_name="member", **kw
        )
        assert expected["pr"].dims == (("member",) if dim else ())
        xr.testing.assert_allclose(metrics[name], expected.compute())
    for res, exp in zip(hist, calc_histdata_xr(x0, x1, **kw)):
        xr.testing.assert_identical(res, exp)
    with pytest.raises(ValueError, match="Shape mismatch"):
        calc_flat_pdf_xr(x0, x1, typedistances=names, **kw)


@pytest.mark.parametrize("var", ["pr", "tasmax"])
def test_monthly_cycle_is_lazy_and_matches_numpy(var: str) -> None:
    """The monthly cycle triggers no Dask compute and equals the NumPy result."""
    import dask

    from ml_evaluation.evaluation import signal

    rng = np.random.default_rng(0)
    time = pd.date_range("2000-01-01", "2001-12-31")
    ds = xr.Dataset(
        {var: (("time", "lat", "lon"), rng.gamma(0.6, 5.0, (len(time), 3, 4)))},
        coords={"time": time, "lat": np.arange(3.0), "lon": np.arange(4.0)},
    )

    def _no_compute(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("computed eagerly")

    specs = signal.build_index_specs()
    for key in signal.signal_index_keys(var):
        with dask.config.set(scheduler=_no_compute):
            lazy = signal._monthly_cycle(ds.chunk(time=100), var, specs[key])
        assert lazy.chunks is not None
        expected = signal._monthly_cycle(ds, var, specs[key])
        assert expected.dims == ("month",) and set(expected.coords) == {"month"}
        xr.testing.assert_allclose(lazy.compute(), expected)


# ---------------------------------------------------------------------------
# mean_spread_skill_ratio
# ---------------------------------------------------------------------------


def _spread_skill_pair() -> tuple[xr.Dataset, xr.Dataset]:
    """
    Three-member ensemble over three points (lat = 0, 1, 2):

    - 0: members are target + (0, 1, 2), so the ensemble mean is off by 1
    - 1: members are target + (-1, 0, 1), so the ensemble mean is right up to
      rounding while the spread is not zero
    - 2: always dry in the target and in every member
    """
    rng = np.random.default_rng(0)
    target = rng.gamma(1.0, 2.0, (60, 3, 1))
    target[:, 2] = 0.0
    offsets = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
    members = target[None] + offsets[:, None, :, None]
    coords = {
        "time": pd.date_range("2000-01-01", periods=60),
        "lat": np.arange(3.0),
        "lon": [0.0],
    }
    x0 = xr.Dataset({"pr": (("time", "lat", "lon"), target)}, coords)
    x1 = xr.Dataset({"pr": (("member", "time", "lat", "lon"), members)}, coords)
    return x0, x1


@pytest.mark.parametrize("chunked", [False, True])
def test_mean_spread_skill_ratio_masks_zero_error(chunked: bool) -> None:
    """The ratio is NaN, not inf or huge, where the ensemble-mean error is ~0."""
    x0, x1 = _spread_skill_pair()
    # Rounding leaves a tiny non-zero error, which an == 0 check would miss
    rmse = np.sqrt(((x1["pr"].mean("member") - x0["pr"]) ** 2).mean("time"))
    assert 0.0 < rmse.isel(lat=1).item() < 1e-12
    if chunked:
        x0, x1 = x0.chunk(time=20), x1.chunk(time=20)

    ratio = mean_spread_skill_ratio(x0, x1, "pr", dim="time")["pr"].compute()

    assert ratio.dims == ("lat", "lon")
    # Variance 2/3, times (n + 1) / (n - 1) = 2 for 3 members, over an RMSE of 1
    expected = np.sqrt(4.0 / 3.0)
    np.testing.assert_allclose(ratio.values[:, 0], [expected, np.nan, np.nan])
    # The masked points do not contaminate the spatial mean
    np.testing.assert_allclose(ratio.mean().item(), expected)


def test_mean_spread_skill_ratio_all_dims_keeps_zero_error_points() -> None:
    """Pooled over all dims, points with no error still count in the ratio."""
    x0, x1 = _spread_skill_pair()
    ratio = mean_spread_skill_ratio(x0, x1, "pr", dim=("time", "lat", "lon"))["pr"]
    # Mean corrected variance (4/3 + 4/3 + 0) / 3 over a mean squared error of 1/3
    np.testing.assert_allclose(ratio.item(), np.sqrt(8.0 / 3.0))


def test_mean_spread_skill_ratio_small_units_not_masked() -> None:
    """Small but meaningful errors (e.g. pr in kg m-2 s-1) are not masked."""
    x0, x1 = _spread_skill_pair()
    scale = 1.0 / 86400.0
    ratio = mean_spread_skill_ratio(x0 * scale, x1 * scale, "pr", dim="time")["pr"]
    np.testing.assert_allclose(ratio.values[0, 0], np.sqrt(4.0 / 3.0))
