# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import Any
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import pytest
from ml_evaluation.evaluation import indices
from ml_evaluation.evaluation.diagnostics import (
    bias_index,
    calc_pdf_metric_nparray,
    calc_pdf_metric_xr,
    psd,
    ralsd,
    ratio_index,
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
