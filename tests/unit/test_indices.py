# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import pytest
from ml_evaluation.evaluation.indices import (
    mean,
    season_quantile,
    calday_quantile,
    threshold_dayofyear,
    match_threshold_calendar,
    threshold_nan_days,
    threshold_year_gaps,
    _noleap_to_leap_dayofyear,
    ann_extrema,
    ann_freq_wrt_array,
    ann_maxspell_wrt_array,
    ann_spellfreq_wrt_array,
    ann_sum_wrt_array,
    ann_sdii,
    lag1_corr,
    interannual_var,
)


@pytest.fixture
def dummy_dataset() -> xr.Dataset:
    """
    Generate a dummy climate dataset for testing indices.

    Creates a dataset containing daily maximum temperature data ('tasmax')
    over 5 days for a 2x2 grid.

    Parameters
    ----------
    None

    Returns
    -------
    xr.Dataset
        Dummy dataset for testing.
    """
    times = pd.date_range("2026-01-01", periods=5, freq="D")
    lats = [45.0, 46.0]
    lons = [10.0, 11.0]

    # 5 days, 2 latitudes, 2 longitudes
    # Temperature values in Kelvin: around 295K (22C) to 305K (32C)
    data = np.array(
        [
            [[295.0, 296.0], [297.0, 298.0]],
            [[301.0, 302.0], [303.0, 304.0]],
            [[298.0, 299.0], [300.0, 301.0]],
            [[305.0, 306.0], [307.0, 308.0]],
            [[296.0, 297.0], [298.0, 299.0]],
        ]
    )

    ds = xr.Dataset(
        {"tasmax": (["time", "lat", "lon"], data)},
        coords={"time": times, "lat": lats, "lon": lons},
    )
    return ds


def test_mean_index(dummy_dataset: xr.Dataset) -> None:
    """
    Test the mean index calculation over the time dimension.

    Parameters
    ----------
    dummy_dataset : xr.Dataset
        Fixture providing the dummy dataset.

    Returns
    -------
    None
    """
    result = mean(dummy_dataset, "tasmax")
    assert "time" not in result.dims
    assert result["tasmax"].shape == (2, 2)
    # Expected mean for point (0, 0) is (295+301+298+305+296)/5 = 299.0
    assert float(result["tasmax"].sel(lat=45.0, lon=10.0)) == 299.0


def test_plus_indices(dummy_dataset: xr.Dataset) -> None:
    """
    Test generalised versions of indices.

    Parameters
    ----------
    dummy_dataset : xr.Dataset
        Fixture providing the dummy dataset.

    Returns
    -------
    None
    """
    # Test season_quantile
    q_val = season_quantile(dummy_dataset, "tasmax", 0.5)
    assert float(q_val["tasmax"].sel(lat=45.0, lon=10.0)) == 298.0

    # Test ann_extrema
    ext_max = ann_extrema(dummy_dataset, "tasmax", maxmin="max", cmean=True)
    assert float(ext_max["tasmax"].sel(lat=45.0, lon=10.0)) == 305.0

    # Test ann_freq_wrt_array
    freq = ann_freq_wrt_array(
        dummy_dataset, "tasmax", threshold=300.0, relation="gt", cmean=True
    )
    assert float(freq["tasmax"].sel(lat=45.0, lon=10.0)) == 2.0

    # Test ann_maxspell_wrt_array
    spell = ann_maxspell_wrt_array(
        dummy_dataset, "tasmax", threshold=300.0, relation="lt", cmean=True
    )
    # The condition is tasmax < 300. For (0,0):
    # 295 (<300: T)
    # 301 (<300: F)
    # 298 (<300: T)
    # 305 (<300: F)
    # 296 (<300: T)
    # Max consecutive spell length is 1.
    assert float(spell["tasmax"].sel(lat=45.0, lon=10.0)) == 1.0

    # Test ann_sdii
    sdii_val = ann_sdii(dummy_dataset, "tasmax", wet_threshold=300.0, cmean=True)
    # Values above 300: 301 and 305. Mean: 303.0
    assert float(sdii_val["tasmax"].sel(lat=45.0, lon=10.0)) == 303.0

    # Test interannual_var
    ivar = interannual_var(dummy_dataset, "tasmax")
    # A single year, so standard deviation of the single year mean across years is 0.0
    assert float(ivar["tasmax"].sel(lat=45.0, lon=10.0)) == 0.0

    # Test lag1_corr
    lcorr = lag1_corr(dummy_dataset, "tasmax")
    assert "tasmax" in lcorr


def test_ann_spellfreq_wrt_array() -> None:
    """
    Test counting of days in spells of at least ``min_length`` event days.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    # Event days (value 1 > 0.5): runs of length 2, 6, 3 and 7 within 2026
    pattern = [1, 1, 0] + [1] * 6 + [0] + [1] * 3 + [0] + [1] * 7 + [0]
    times = pd.date_range("2026-01-01", periods=len(pattern), freq="D")
    ds = xr.Dataset(
        {"tas": (["time", "lat", "lon"], np.array(pattern, float)[:, None, None])},
        coords={"time": times, "lat": [45.0], "lon": [10.0]},
    )

    res = ann_spellfreq_wrt_array(ds, "tas", threshold=0.5, min_length=6, cmean=True)
    assert float(res["tas"].squeeze()) == 13.0  # 6 + 7

    res = ann_spellfreq_wrt_array(ds, "tas", threshold=0.5, min_length=3, cmean=True)
    assert float(res["tas"].squeeze()) == 16.0  # 6 + 3 + 7

    # min_length=1 reduces to the plain event-day count
    res = ann_spellfreq_wrt_array(ds, "tas", threshold=0.5, min_length=1, cmean=True)
    freq = ann_freq_wrt_array(ds, "tas", threshold=0.5, cmean=True)
    assert float(res["tas"].squeeze()) == float(freq["tas"].squeeze()) == 18.0

    with pytest.raises(ValueError):
        ann_spellfreq_wrt_array(ds, "tas", threshold=0.5, min_length=0)


def test_event_indices_preserve_masked_pixels() -> None:
    """Fully missing pixels stay NaN (like ann_sum_wrt_array), not 0."""
    times = pd.date_range("2025-01-01", "2026-12-31", freq="D")
    data = np.full((times.size, 1, 2), 1.0)
    data[:, 0, 1] = np.nan  # masked pixel, e.g. sea in a land-only field
    ds = xr.Dataset(
        {"tas": (["time", "lat", "lon"], data)},
        coords={"time": times, "lat": [45.0], "lon": [10.0, 11.0]},
    )

    results = [
        ann_freq_wrt_array(ds, "tas", threshold=0.5),
        ann_maxspell_wrt_array(ds, "tas", threshold=0.5),
        ann_spellfreq_wrt_array(ds, "tas", threshold=0.5, min_length=3),
    ]
    for res in results:
        assert res["tas"].sel(lon=11.0).isnull().all()
        assert res["tas"].sel(lon=10.0).notnull().all()
        assert (res["tas"].sel(lon=10.0) > 0).all()


@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize("day_of_year", [False, True])
def test_event_indices_nan_threshold_gives_nan(
    day_of_year: bool, use_dask: bool
) -> None:
    """Pixels with valid data but a missing threshold are NaN, not 0 (or 365)."""
    times = pd.date_range("2025-01-01", "2026-12-31", freq="D")
    coords = {"lat": [45.0], "lon": [10.0, 11.0]}
    ds = xr.Dataset(
        {"tas": (["time", "lat", "lon"], np.ones((times.size, 1, 2)))},
        coords={"time": times, **coords},
    )
    threshold = xr.Dataset(
        {"tas": (["lat", "lon"], np.array([[0.5, np.nan]]))}, coords=coords
    )
    if day_of_year:
        threshold = threshold.expand_dims(dayofyear=np.arange(1, 367))
    if use_dask:
        ds, threshold = ds.chunk(time=100), threshold.chunk()

    for season, n_days in ((None, 365), ("DJF", 90), ("JJA", 92)):
        kwargs: dict[str, Any] = dict(threshold=threshold, season=season)
        results = [
            ann_freq_wrt_array(ds, "tas", **kwargs),
            ann_maxspell_wrt_array(ds, "tas", **kwargs),
            ann_spellfreq_wrt_array(ds, "tas", min_length=3, **kwargs),
            ann_sum_wrt_array(ds, "tas", **kwargs),
        ]
        for res in results:
            assert (res["tas"].sel(lon=10.0) == n_days).all()
            assert res["tas"].sel(lon=11.0).isnull().all()

    # NaN != NaN is True, so 'ne' used to count every day as an event
    res = ann_freq_wrt_array(ds, "tas", threshold=threshold, relation="ne")
    assert res["tas"].sel(lon=11.0).isnull().all()


def test_event_indices_partly_nan_threshold() -> None:
    """Days of year without a threshold count as non-events, like missing data."""
    times = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    coords = {"lat": [45.0], "lon": [10.0]}
    ds = xr.Dataset(
        {"tas": (["time", "lat", "lon"], np.ones((times.size, 1, 1)))},
        coords={"time": times, **coords},
    )
    values = np.full((366, 1, 1), 0.5)
    values[:30] = np.nan
    threshold = xr.Dataset(
        {"tas": (["dayofyear", "lat", "lon"], values)},
        coords={"dayofyear": np.arange(1, 367), **coords},
    )

    for index_fn in (
        ann_freq_wrt_array,
        ann_maxspell_wrt_array,
        ann_spellfreq_wrt_array,
        ann_sum_wrt_array,
    ):
        assert (index_fn(ds, "tas", threshold=threshold)["tas"] == 335).all()


def test_calday_quantile_members() -> None:
    """Window dim must not clash with a 'member' dim; pool_dim pools members."""
    times = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    rng = np.random.default_rng(0)
    data = rng.random((3, len(times), 2, 2))
    ds = xr.Dataset(
        {"tasmax": (["member", "time", "lat", "lon"], data)},
        coords={
            "member": [0, 1, 2],
            "time": times,
            "lat": [0.0, 1.0],
            "lon": [0.0, 1.0],
        },
    )

    # Per-member thresholds (member dim kept)
    per_member = calday_quantile(ds, "tasmax", q=0.9)
    assert dict(per_member["tasmax"].sizes) == {
        "dayofyear": 366,
        "member": 3,
        "lat": 2,
        "lon": 2,
    }
    expected_m1 = calday_quantile(ds.isel(member=1, drop=True), "tasmax", q=0.9)
    xr.testing.assert_allclose(
        per_member["tasmax"].sel(member=1, drop=True), expected_m1["tasmax"]
    )

    # Pooled threshold (member dim reduced)
    pooled = calday_quantile(ds, "tasmax", q=0.9, pool_dim="member")
    assert dict(pooled["tasmax"].sizes) == {"dayofyear": 366, "lat": 2, "lon": 2}

    # Check one value against a direct computation: Jan 3 of both years,
    # +/- 2 days, all members, pooled together
    doy3 = times.dayofyear == 3
    idx = np.concatenate([np.where(doy3)[0] + s for s in range(-2, 3)])
    expected = np.quantile(data[:, idx, 0, 0], 0.9)
    np.testing.assert_allclose(pooled["tasmax"].sel(dayofyear=3).values[0, 0], expected)


def _daily_ds(calendar: str, start: str = "2000-01-01", end: str = "2003-12-30"):
    times = xr.date_range(start, end, freq="D", calendar=calendar, use_cftime=True)
    rng = np.random.default_rng(1)
    return xr.Dataset(
        {"tas": (["time", "lat"], rng.random((len(times), 2)))},
        coords={"time": times, "lat": [0.0, 1.0]},
    )


def test_calday_quantile_standard_drops_feb29() -> None:
    """Standard calendar: quantiles on a noleap year, 29 Feb copied from 28 Feb."""
    ds = _daily_ds("standard", end="2003-12-31")
    res = calday_quantile(ds, "tas", q=0.9)["tas"]
    ref = calday_quantile(ds.convert_calendar("noleap"), "tas", q=0.9)["tas"]

    assert res.sizes["dayofyear"] == 366
    np.testing.assert_array_equal(res["dayofyear"], np.arange(1, 367))
    # Up to 28 Feb unchanged, 29 Feb = 28 Feb, then shifted by one day
    xr.testing.assert_equal(
        res.sel(dayofyear=slice(1, 59)), ref.sel(dayofyear=slice(1, 59))
    )
    xr.testing.assert_equal(
        res.sel(dayofyear=60, drop=True), ref.sel(dayofyear=59, drop=True)
    )
    np.testing.assert_array_equal(
        res.sel(dayofyear=slice(61, 366)).values,
        ref.sel(dayofyear=slice(60, 365)).values,
    )

    # Dec 31 uses every year, not just leap years: +/-2 days around Dec 31
    # (not wrapping onto the start of the record for the last Dec 31)
    noleap = ds.convert_calendar("noleap")["tas"].values[:, 0]
    dec31 = np.where(ds.convert_calendar("noleap")["time"].dt.dayofyear == 365)[0]
    idx = np.concatenate([dec31 + s for s in range(-2, 3)])
    idx = idx[idx < len(noleap)]
    np.testing.assert_allclose(
        res.sel(dayofyear=366).values[0], np.quantile(noleap[idx], 0.9)
    )


@pytest.mark.parametrize("calendar", ["standard", "noleap", "360_day"])
def test_calday_quantile_window_does_not_bridge_gaps(calendar: str) -> None:
    """A missing month is NaN-filled, so the day-window stops at the gap."""
    ds = _daily_ds(calendar)
    # Value = month, so any day borrowed from across the gap shows up
    ds["tas"] = ds["time"].dt.month.astype(float).broadcast_like(ds["tas"])
    gappy = ds.sel(time=ds["time"].dt.month != 2)

    hi = calday_quantile(gappy, "tas", q=1.0)["tas"].isel(lat=0)
    lo = calday_quantile(gappy, "tas", q=0.0)["tas"].isel(lat=0)

    jan_end = 30 if calendar == "360_day" else 31
    mar1 = 60 if calendar == "noleap" else 61
    # Last day of January only sees January; 1 March only sees March
    assert float(hi.sel(dayofyear=jan_end)) == 1.0
    assert float(lo.sel(dayofyear=mar1)) == 3.0
    # The window reaches no further than 2 days: 3 Jan / 28 Feb unaffected
    assert float(lo.sel(dayofyear=jan_end)) == 1.0
    assert float(hi.sel(dayofyear=mar1)) == 3.0
    # February has no threshold: NaN on a 366-day layout, else absent
    feb = hi.reindex(dayofyear=np.arange(jan_end + 1, mar1))
    assert feb.isnull().all()


@pytest.mark.parametrize("calendar", ["standard", "noleap", "360_day"])
def test_calday_quantile_window_does_not_wrap(calendar: str) -> None:
    """The record's last days do not borrow its first days, nor the reverse."""
    # Record ends on 30 Nov: wrapping would put January next to it
    ds = _daily_ds(calendar, end="2003-11-30")
    ds["tas"] = ds["time"].dt.month.astype(float).broadcast_like(ds["tas"])

    hi = calday_quantile(ds, "tas", q=1.0)["tas"].isel(lat=0)
    lo = calday_quantile(ds, "tas", q=0.0)["tas"].isel(lat=0)

    jan1, nov30 = 1, {"standard": 335, "noleap": 334, "360_day": 330}[calendar]
    # 30 Nov only sees November (+ early Dec of earlier years), never January
    assert float(lo.sel(dayofyear=nov30)) == 11.0
    # 1 Jan sees January and late December of earlier years, never November
    assert float(lo.sel(dayofyear=jan1)) == 1.0
    assert float(hi.sel(dayofyear=jan1)) == 12.0


@pytest.mark.parametrize("calendar, n_doy", [("noleap", 365), ("360_day", 360)])
def test_calday_quantile_other_calendars_unchanged(calendar: str, n_doy: int) -> None:
    """Calendars without leap days are not converted."""
    res = calday_quantile(_daily_ds(calendar), "tas", q=0.9)
    assert res.sizes["dayofyear"] == n_doy


@pytest.mark.parametrize("calendar", ["standard", "noleap", "360_day"])
def test_calday_quantile_several_q_match_single_calls(calendar: str) -> None:
    """A list of quantiles gives a quantile dimension matching one call per q."""
    ds = _daily_ds(calendar)
    both = calday_quantile(ds, "tas", q=[0.9, 0.1])["tas"]
    assert list(both["quantile"].values) == [0.9, 0.1]
    for q in (0.9, 0.1):
        single = calday_quantile(ds, "tas", q=q)["tas"]
        assert "quantile" not in single.dims
        xr.testing.assert_identical(both.sel(quantile=q), single)


def _calday_members_ds(calendar: str = "standard", masked: bool = False) -> xr.Dataset:
    """Three members on a small curvilinear grid, optionally with a masked point."""
    times = xr.date_range(
        "2000-01-01", "2002-12-30", freq="D", calendar=calendar, use_cftime=True
    )
    rng = np.random.default_rng(2)
    data = rng.normal(290.0, 5.0, (len(times), 3, 4, 5)).astype("float32")
    if masked:
        data[:, :, 0, 0] = np.nan
    data[::7, 1, 2, 3] = np.nan  # some missing days
    lat2d = np.arange(20.0).reshape(4, 5)
    return xr.Dataset(
        {"tas": (["time", "member", "rlat", "rlon"], data, {"units": "K"})},
        coords={
            "time": times,
            "member": [0, 1, 2],
            "rlat": np.arange(4.0),
            "rlon": np.arange(5.0),
            "lat": (["rlat", "rlon"], lat2d, {"units": "degrees_north"}),
            "height": 2.0,
        },
        attrs={"source": "test"},
    )


def _assert_calday_dask_matches_numpy(ds: xr.Dataset, **kwargs) -> None:
    """Lazy and eager calday_quantile give the same values and metadata."""
    pytest.importorskip("dask")
    chunks = {d: 2 for d in ds["tas"].dims if d != "time"} | {"time": 100}
    lazy = calday_quantile(ds.chunk(chunks), "tas", **kwargs)
    assert lazy["tas"].chunks is not None  # still lazy
    eager = calday_quantile(ds, "tas", **kwargs)
    computed = lazy.compute()
    assert computed["tas"].dtype == lazy["tas"].dtype == np.float64
    if eager["tas"].dtype == np.float64:
        xr.testing.assert_identical(computed, eager)
    else:
        # NumPy returns float32 when the first grid point is all NaN
        xr.testing.assert_allclose(computed, eager, rtol=1e-6)
        xr.testing.assert_identical(computed.drop_vars("tas"), eager.drop_vars("tas"))
        assert computed["tas"].dims == eager["tas"].dims
        assert computed["tas"].attrs == eager["tas"].attrs


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("pool_dim", [None, "member"])
@pytest.mark.parametrize("q", [0.9, [0.9, 0.1]])
def test_calday_quantile_dask_matches_numpy(
    q: float | list[float], pool_dim: str | None, masked: bool
) -> None:
    """Single or several quantiles, separate or pooled members, masked points."""
    ds = _calday_members_ds(masked=masked)
    _assert_calday_dask_matches_numpy(ds, q=q, pool_dim=pool_dim)


@pytest.mark.parametrize("gap", [False, True])
@pytest.mark.parametrize("calendar", ["standard", "noleap", "360_day"])
def test_calday_quantile_dask_calendars_and_gaps(calendar: str, gap: bool) -> None:
    """Every calendar, with and without a month missing from the record."""
    ds = _calday_members_ds(calendar).isel(member=0, drop=True)
    if gap:
        ds = ds.sel(time=ds["time"].dt.month != 2)
    _assert_calday_dask_matches_numpy(ds, q=[0.9, 0.1])


@pytest.mark.parametrize("pool_dim", [None, "member"])
def test_calday_quantile_dask_blocks(
    monkeypatch: pytest.MonkeyPatch, pool_dim: str | None
) -> None:
    """Few tasks, not some per calendar day, and blocks within the size limit."""
    pytest.importorskip("dask")
    ds = _calday_members_ds()
    series_bytes = ds.sizes["time"] * 4 * (3 if pool_dim else 1)
    monkeypatch.setattr(
        "ml_evaluation.evaluation.indices._CALDAY_BLOCK_SIZE", f"{6 * series_bytes}B"
    )
    lazy = calday_quantile(ds.chunk(time=-1), "tas", q=[0.9, 0.1], pool_dim=pool_dim)
    res = lazy["tas"]
    out_dims = ("dayofyear", "quantile")
    sizes = [max(res.chunksizes[d]) for d in res.dims if d not in out_dims]
    assert res.data.npartitions > 1
    assert np.prod(sizes) <= 6
    assert len(dict(res.__dask_graph__())) < 20 * res.data.npartitions


def test_calday_quantile_absent_pool_dim_warns_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An absent pool_dim is reported and ignored, with or without Dask."""
    ds = _calday_members_ds().isel(member=0, drop=True)
    for data in (ds, ds.chunk(time=100)):
        res = calday_quantile(data, "tas", q=0.9, pool_dim="member")
        assert capsys.readouterr().out.count("nothing is pooled") == 1
        expected = calday_quantile(ds, "tas", q=0.9)
        xr.testing.assert_identical(res.compute(), expected)


@pytest.mark.parametrize("calendar", ["standard", "noleap"])
def test_threshold_dayofyear_matches_calendar_dates(calendar: str) -> None:
    """A 366-day threshold is looked up by calendar date in any year."""
    thresh = xr.DataArray(
        np.arange(1, 367), dims="dayofyear", coords={"dayofyear": np.arange(1, 367)}
    )
    time = _daily_ds(calendar)["time"]
    looked_up = thresh.sel(dayofyear=threshold_dayofyear(time, thresh))

    # Expected: the day of year the same date has in leap year 2000
    expected = [
        xr.date_range(
            f"2000-{m:02d}-{d:02d}", periods=1, calendar="standard", use_cftime=True
        )[0].dayofyr
        for m, d in zip(time.dt.month.values, time.dt.day.values)
    ]
    np.testing.assert_array_equal(looked_up.values, expected)


def test_threshold_dayofyear_other_lengths_plain() -> None:
    """Thresholds not of length 366 use the plain day of year."""
    thresh = xr.DataArray(
        np.zeros(365), dims="dayofyear", coords={"dayofyear": np.arange(1, 366)}
    )
    time = _daily_ds("noleap")["time"]
    xr.testing.assert_equal(threshold_dayofyear(time, thresh), time.dt.dayofyear)


def _doy_threshold(n: int) -> xr.Dataset:
    """Threshold whose value is its own day of year, on 2 latitudes."""
    doy = np.arange(1, n + 1)
    return xr.Dataset(
        {"tas": (["dayofyear", "lat"], np.repeat(doy[:, None], 2, axis=1))},
        coords={"dayofyear": doy, "lat": [0.0, 1.0]},
    )


@pytest.mark.parametrize(
    "n_src, calendar",
    [
        (366, "standard"),
        (366, "proleptic_gregorian"),
        (366, "noleap"),
        (365, "noleap"),
        (366, "all_leap"),
        (360, "360_day"),
    ],
)
def test_match_threshold_calendar_unchanged(n_src: int, calendar: str) -> None:
    """Thresholds already usable on the data calendar are returned as is."""
    thresh = _doy_threshold(n_src)
    assert match_threshold_calendar(thresh, calendar) is thresh


@pytest.mark.parametrize("calendar", ["standard", "julian", "all_leap"])
def test_match_threshold_calendar_noleap_to_leap(calendar: str) -> None:
    """A 365-day threshold gets the 366-day layout of calday_quantile."""
    thresh = _doy_threshold(365)
    out = match_threshold_calendar(thresh, calendar)
    xr.testing.assert_equal(out, _noleap_to_leap_dayofyear(thresh))
    assert out.sizes["dayofyear"] == 366
    assert out["tas"].sel(dayofyear=60, lat=0.0) == 59  # 29 Feb = 28 Feb


def test_match_threshold_calendar_leap_to_360() -> None:
    """A 366-day threshold drops 29 Feb, then is mapped by year fraction."""
    out = match_threshold_calendar(_doy_threshold(366), "360_day")
    assert out.sizes["dayofyear"] == 360
    np.testing.assert_array_equal(out["dayofyear"], np.arange(1, 361))
    vals = out["tas"].sel(lat=0.0).values
    assert 60 not in vals  # 29 February dropped
    assert vals[0] == 1 and vals[-1] == 366
    assert np.all(np.diff(vals) >= 1)  # dates kept in order, none repeated


def test_match_threshold_calendar_360_to_standard() -> None:
    """A 360-day threshold is spread over 365 days, then given 29 February."""
    out = match_threshold_calendar(_doy_threshold(360), "standard")
    assert out.sizes["dayofyear"] == 366
    vals = out["tas"].sel(lat=0.0).values
    assert vals[0] == 1 and vals[-1] == 360
    assert set(vals) == set(range(1, 361))  # every source day used
    assert np.all(np.diff(vals) >= 0)


def test_match_threshold_calendar_lookup_on_360_day_data() -> None:
    """A standard-calendar threshold converted to 360_day is looked up on every date."""
    time = _daily_ds("360_day")["time"]
    out = match_threshold_calendar(_doy_threshold(366), "360_day")
    looked_up = out.sel(dayofyear=threshold_dayofyear(time, out))
    assert looked_up.sizes["time"] == time.sizes["time"]


def test_match_threshold_calendar_no_dayofyear() -> None:
    """Thresholds without a dayofyear dimension are unchanged."""
    thresh = xr.Dataset({"tas": ("lat", [1.0, 2.0])}, coords={"lat": [0.0, 1.0]})
    assert match_threshold_calendar(thresh, "360_day") is thresh


def test_match_threshold_calendar_errors() -> None:
    """Unknown calendars and threshold lengths are rejected."""
    with pytest.raises(ValueError, match="Unknown calendar"):
        match_threshold_calendar(_doy_threshold(365), "not_a_calendar")
    bad = _doy_threshold(3).assign_coords(dayofyear=[1, 400, 401])
    with pytest.raises(ValueError, match="increasing days of year"):
        match_threshold_calendar(bad, "standard")


@pytest.mark.parametrize("calendar", ["noleap", "360_day"])
def test_match_threshold_calendar_partial_year_unchanged(
    calendar: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A threshold from one season of data is used as it is, with a warning."""
    ds = _daily_ds(calendar, start="2000-06-01", end="2001-08-30")
    thresh = calday_quantile(ds.sel(time=ds["time"].dt.season == "JJA"), "tas", 0.9)
    assert thresh.sizes["dayofyear"] < 360
    for data_calendar in (calendar, "standard"):
        assert match_threshold_calendar(thresh, data_calendar) is thresh
        assert "cannot be checked" in capsys.readouterr().out


def test_threshold_nan_days() -> None:
    """Only days NaN over the whole grid and needed by the data are reported."""
    thresh = _doy_threshold(366).astype(float)
    thresh["tas"].loc[dict(dayofyear=[10, 11, 200])] = np.nan  # whole grid
    thresh["tas"].loc[dict(dayofyear=20, lat=0.0)] = np.nan  # one point only
    thresh["tas"].loc[dict(dayofyear=300)] = np.nan  # not needed below

    time = _daily_ds("standard", start="2001-01-01", end="2001-08-31")["time"]
    days, n_steps = threshold_nan_days(thresh, time, var="tas")
    # 2001 is not a leap year: 19 July (doy 200 in 2001) is looked up as 201,
    # so threshold day 200 (18 July) is needed by 18 July only
    np.testing.assert_array_equal(days, [10, 11, 200])
    assert n_steps == 3

    full = _doy_threshold(366)
    days, n_steps = threshold_nan_days(full, time, var="tas")
    assert days.size == 0 and n_steps == 0


def test_threshold_nan_days_members() -> None:
    """With members, a day counts only if it is NaN for every member."""
    thresh = (
        _doy_threshold(365).astype(float).expand_dims(member=[0, 1]).copy(deep=True)
    )
    thresh["tas"].loc[dict(dayofyear=5)] = np.nan
    thresh["tas"].loc[dict(dayofyear=6, member=0)] = np.nan
    time = _daily_ds("noleap", start="2001-01-01", end="2001-01-31")["time"]
    days, n_steps = threshold_nan_days(thresh, time, var="tas")
    np.testing.assert_array_equal(days, [5])
    assert n_steps == 1


@pytest.mark.parametrize(
    "calendar, nan_days, absent",
    [
        # Leap-day calendar: padded to 366 days, outside JJA is NaN
        ("standard", np.r_[1:153, 245:367], np.array([], dtype=int)),
        # Other calendars: only the days in the data are written
        ("noleap", np.array([], dtype=int), np.r_[1:152, 244:366]),
        ("360_day", np.array([], dtype=int), np.r_[1:151, 241:361]),
    ],
)
def test_threshold_year_gaps_one_season(
    calendar: str, nan_days: np.ndarray, absent: np.ndarray
) -> None:
    """A threshold from JJA data reports the rest of the year as NaN or absent."""
    ds = _daily_ds(calendar, start="2000-01-01", end="2001-12-30")
    thresh = calday_quantile(ds.sel(time=ds["time"].dt.season == "JJA"), "tas", 0.9)
    got_nan, got_absent = threshold_year_gaps(thresh, calendar, var="tas")
    np.testing.assert_array_equal(got_nan, nan_days)
    np.testing.assert_array_equal(got_absent, absent)


@pytest.mark.parametrize("calendar", ["standard", "noleap", "360_day"])
def test_threshold_year_gaps_whole_year(calendar: str) -> None:
    """A threshold from whole years has no gaps."""
    end = "2001-12-30" if calendar == "360_day" else "2001-12-31"
    thresh = calday_quantile(_daily_ds(calendar, end=end), "tas", 0.9)
    got_nan, got_absent = threshold_year_gaps(thresh, calendar, var="tas")
    assert got_nan.size == 0 and got_absent.size == 0


def test_threshold_year_gaps_unknown_calendar() -> None:
    """Unknown calendars are rejected."""
    with pytest.raises(ValueError, match="Unknown calendar"):
        threshold_year_gaps(_doy_threshold(365), "not_a_calendar")


def test_season_quantile_members() -> None:
    """pool_dim pools members into one quantile; otherwise kept per member."""
    times = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    rng = np.random.default_rng(0)
    data = rng.random((3, len(times), 2, 2))
    ds = xr.Dataset(
        {"tasmax": (["member", "time", "lat", "lon"], data)},
        coords={
            "member": [0, 1, 2],
            "time": times,
            "lat": [0.0, 1.0],
            "lon": [0.0, 1.0],
        },
    )

    # Per-member quantiles (member dim kept)
    per_member = season_quantile(ds, "tasmax", q=0.9)
    assert dict(per_member["tasmax"].sizes) == {"member": 3, "lat": 2, "lon": 2}

    # Pooled quantile (member dim reduced), checked against a direct computation
    pooled = season_quantile(ds, "tasmax", q=0.9, pool_dim="member")
    assert dict(pooled["tasmax"].sizes) == {"lat": 2, "lon": 2}
    np.testing.assert_allclose(
        pooled["tasmax"].values[0, 0], np.quantile(data[:, :, 0, 0], 0.9)
    )

    # Absent pool_dim is ignored
    no_pool = season_quantile(
        ds.isel(member=0, drop=True), "tasmax", q=0.9, pool_dim="member"
    )
    assert dict(no_pool["tasmax"].sizes) == {"lat": 2, "lon": 2}


def _lag1_reference(ds: xr.Dataset, var: str, month_mask) -> float:
    """Lag-1 correlation using only pairs of consecutive calendar days."""
    s = ds[var].to_series()
    s = s[month_mask(s.index.month)]
    idx = s.index
    pairs = [
        (s.iloc[i], s.iloc[i - 1])
        for i in range(1, len(s))
        if idx[i] - idx[i - 1] == pd.Timedelta(days=1)
    ]
    a, b = np.array(pairs).T
    return float(np.corrcoef(a, b)[0, 1])


@pytest.fixture
def daily_series() -> xr.Dataset:
    """Daily random-walk-ish series starting mid-season (1 April)."""
    times = pd.date_range("2000-04-01", "2003-12-31", freq="D")
    rng = np.random.default_rng(0)
    vals = np.cumsum(rng.normal(size=times.size)) * 0.1 + rng.normal(size=times.size)
    return xr.Dataset({"tas": ("time", vals)}, coords={"time": times})


@pytest.mark.parametrize(
    "season, months",
    [("MAM", [3, 4, 5]), ("DJF", [12, 1, 2]), ("JAN", [1]), ("APR", [4])],
)
def test_lag1_corr_season_boundaries(daily_series, season, months) -> None:
    """Season/month filtering must not pair values across season gaps,
    even when the data does not start on the season's first month."""
    got = float(lag1_corr(daily_series, "tas", season=season)["tas"])
    expected = _lag1_reference(daily_series, "tas", lambda m: np.isin(m, months))
    assert got == pytest.approx(expected)


def test_lag1_corr_time_gap(daily_series) -> None:
    """Missing time steps must not create pairs more than one day apart."""
    ds = daily_series.drop_sel(time=pd.date_range("2001-07-10", "2001-07-19"))
    got = float(lag1_corr(ds, "tas")["tas"])
    expected = _lag1_reference(ds, "tas", lambda m: np.ones(m.size, dtype=bool))
    assert got == pytest.approx(expected)


def test_lag1_corr_nan_values(daily_series) -> None:
    """NaN values only remove the pairs they are part of."""
    ds = daily_series.copy(deep=True)
    ds["tas"][10:15] = np.nan
    got = float(lag1_corr(ds, "tas")["tas"])
    s = ds["tas"].to_series()
    expected = s.corr(s.shift(1))
    assert got == pytest.approx(expected)


def test_lag1_corr_season_case_insensitive(daily_series) -> None:
    """Lower-case season labels behave like upper-case ones."""
    lower = lag1_corr(daily_series, "tas", season="djf")
    upper = lag1_corr(daily_series, "tas", season="DJF")
    xr.testing.assert_allclose(lower, upper)


def test_filter_by_monthseason_labels(daily_series) -> None:
    """Annual aliases and None skip filtering; unknown labels raise."""
    from ml_evaluation.evaluation.utils import filter_by_monthseason

    for label in (None, "ANN", "annual"):
        assert (
            filter_by_monthseason(daily_series, label).sizes["time"]
            == (daily_series.sizes["time"])
        )
    jja = filter_by_monthseason(daily_series, " jja ")
    assert set(np.unique(jja["time.month"])) == {6, 7, 8}
    with pytest.raises(ValueError, match="Unrecognised season"):
        filter_by_monthseason(daily_series, "summer")
