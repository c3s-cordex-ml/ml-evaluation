# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from ml_evaluation.transformations import align_calendar, standardize_precip_units


def test_align_calendar_no_align() -> None:
    """
    Test align_calendar function when align_leap_days is None.

    Returns
    -------
    None
    """
    times = xr.date_range("2020-02-27", "2020-03-02", calendar="standard", freq="D")
    ds = xr.Dataset(
        {"temp": (["time"], np.arange(len(times), dtype=float))},
        coords={"time": times},
    )
    aligned = align_calendar(ds, align_leap_days=None)
    xr.testing.assert_identical(ds, aligned)


def test_align_calendar_align_leap_days() -> None:
    """
    Test align_calendar function when align_leap_days is "fill".

    Converts a no-leap calendar dataset to a standard calendar and
    verifies that February 29th is added and forward-filled.

    Returns
    -------
    None
    """
    times = xr.date_range("2020-02-27", "2020-03-02", calendar="noleap", freq="D")
    ds = xr.Dataset(
        {"temp": (["time"], np.arange(len(times), dtype=float))},
        coords={"time": times},
    )
    aligned = align_calendar(ds, align_leap_days="fill")

    # The aligned dataset should now have a standard calendar with 5 timestamps (including Feb 29)
    assert len(aligned.time) == 5
    assert "2020-02-29" in aligned.time.dt.strftime("%Y-%m-%d").values

    # Temp value for Feb 29 should be forward-filled from Feb 28
    temp_values = aligned["temp"].values
    expected = np.array([0.0, 1.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(temp_values, expected)


def _precip_ds(values_mmday: np.ndarray, units: str | None, flux: bool) -> xr.Dataset:
    """Build a small ``pr`` dataset, stored as a flux or in mm/day."""
    data = values_mmday / 86400.0 if flux else values_mmday
    attrs = {"long_name": "precipitation"}
    if units is not None:
        attrs["units"] = units
    return xr.Dataset({"pr": (["time"], data, attrs)})


# Daily precipitation in mm/day, including a NaN that must survive.
PR_MMDAY = np.array([0.0, 0.4, 5.0, 32.0, np.nan])


@pytest.mark.parametrize("units", ["kg m-2 s-1", "kg/m2/s", " KG M-2 S-1 "])
def test_standardize_precip_units_labelled_flux(units: str) -> None:
    out = standardize_precip_units(_precip_ds(PR_MMDAY, units, flux=True), "pr")
    np.testing.assert_allclose(out["pr"].values, PR_MMDAY)
    assert out["pr"].attrs["units"] == "mm/day"
    assert out["pr"].attrs["long_name"] == "precipitation"


@pytest.mark.parametrize("units", ["mm/day", "mm day-1", "mm"])
def test_standardize_precip_units_labelled_daily(units: str) -> None:
    out = standardize_precip_units(_precip_ds(PR_MMDAY, units, flux=False), "pr")
    np.testing.assert_allclose(out["pr"].values, PR_MMDAY)
    assert out["pr"].attrs["units"] == "mm/day"


def test_standardize_precip_units_unlabelled_flux_inferred(
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = standardize_precip_units(_precip_ds(PR_MMDAY, None, flux=True), "pr")
    assert "assumed kg m-2 s-1" in capsys.readouterr().out
    np.testing.assert_allclose(out["pr"].values, PR_MMDAY)
    assert out["pr"].attrs["units"] == "mm/day"


def test_standardize_precip_units_unlabelled_daily_inferred(
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = standardize_precip_units(_precip_ds(PR_MMDAY, None, flux=False), "pr")
    assert "assumed mm/day" in capsys.readouterr().out
    np.testing.assert_allclose(out["pr"].values, PR_MMDAY)


def test_standardize_precip_units_mismatched_pair_agree() -> None:
    target = standardize_precip_units(_precip_ds(PR_MMDAY, "mm/day", False), "pr")
    prediction = standardize_precip_units(_precip_ds(PR_MMDAY, None, True), "pr")
    np.testing.assert_allclose(target["pr"].values, prediction["pr"].values)


def test_standardize_precip_units_does_not_modify_input() -> None:
    ds = _precip_ds(PR_MMDAY, "kg m-2 s-1", flux=True)
    standardize_precip_units(ds, "pr")
    assert ds["pr"].attrs["units"] == "kg m-2 s-1"
    np.testing.assert_allclose(ds["pr"].values, PR_MMDAY / 86400.0)


def test_standardize_precip_units_unrecognised_units_raise() -> None:
    with pytest.raises(ValueError, match="Unrecognised units"):
        standardize_precip_units(_precip_ds(PR_MMDAY, "m/s", flux=False), "pr")


def test_standardize_precip_units_all_nan_unlabelled_raise() -> None:
    all_nan = np.full(3, np.nan)
    with pytest.raises(ValueError, match="all values are NaN"):
        standardize_precip_units(_precip_ds(all_nan, None, flux=False), "pr")


def test_standardize_precip_units_non_precip_units_raise() -> None:
    """The caller must only pass precipitation; other units are rejected."""
    ds = xr.Dataset({"tasmax": (["time"], np.array([280.0, 290.0]), {"units": "K"})})
    with pytest.raises(ValueError, match="Unrecognised units"):
        standardize_precip_units(ds, "tasmax")


def _grid_ds(transpose: bool = False, member: bool = False) -> xr.Dataset:
    """
    Daily tasmax (K) on a 3x4 projected grid with 2-D lat/lon, dims (time, y, x).

    If `transpose`, the spatial dims are stored as (x, y), data and lat/lon alike;
    if `member`, an ensemble dimension of 2 members is added.
    """
    rng = np.random.default_rng(seed=42)
    times = xr.date_range("2041-01-01", periods=5, freq="D")
    y, x = np.arange(3.0), np.arange(4.0)
    lat2d = 45.0 + np.add.outer(y, 0.1 * x)
    lon2d = 7.0 + np.add.outer(0.1 * y, x)
    ds = xr.Dataset(
        {"tasmax": (["time", "y", "x"], 280.0 + rng.random((5, 3, 4)))},
        coords={
            "time": times,
            "y": y,
            "x": x,
            "lat": (["y", "x"], lat2d),
            "lon": (["y", "x"], lon2d),
        },
    )
    if member:
        ds = ds.expand_dims(member=[0, 1])
    if transpose:
        ds = ds.transpose(..., "x", "y")
    return ds


@pytest.mark.parametrize("member", [False, True])
def test_align_dims_accepts_transposed_grid(member: bool) -> None:
    """A prediction stored as (x, y) matches a (y, x) reference, untransposed."""
    from ml_evaluation.transformations import align_dims

    x0 = _grid_ds()
    x1 = _grid_ds(transpose=True, member=member)
    assert x1.lat.dims == ("x", "y")

    _, x1_aligned, _ = align_dims(x0, x1)

    # the data keep their stored order (no costly transpose of the data)
    assert x1_aligned.tasmax.dims[-2:] == ("x", "y")
    # values follow their labels: same as the untransposed prediction
    expected = _grid_ds(member=member).tasmax
    if member:
        expected = expected.transpose("member", ...)
    xr.testing.assert_equal(x1_aligned.tasmax.transpose(*expected.dims), expected)


def test_align_dims_mismatched_grid_raises() -> None:
    """Different lat/lon values (not just a different order) still raise."""
    from ml_evaluation.transformations import align_dims

    x0 = _grid_ds()
    x1 = _grid_ds().assign_coords(lon=_grid_ds().lon + 5.0)
    with pytest.raises(ValueError):
        align_dims(x0, x1)


def _regular_ds(lat_name: str, lon_name: str, times=None) -> xr.Dataset:
    """Daily tasmax on a 3x4 regular grid with 1-D horizontal dim coords."""
    if times is None:
        times = xr.date_range("2041-01-01", periods=5, freq="D")
    rng = np.random.default_rng(seed=0)
    return xr.Dataset(
        {
            "tasmax": (
                ["time", lat_name, lon_name],
                280.0 + rng.random((len(times), 3, 4)),
            )
        },
        coords={
            "time": times,
            lat_name: 40.0 + np.arange(3.0),
            lon_name: 5.0 + np.arange(4.0),
        },
    )


@pytest.mark.parametrize(
    "lat_name, lon_name", [("latitude", "longitude"), ("rlat", "rlon")]
)
def test_align_dims_other_horizontal_conventions(lat_name: str, lon_name: str) -> None:
    """Grids named latitude/longitude, or rlat/rlon without lat/lon, are accepted."""
    from ml_evaluation.transformations import align_dims

    x0 = _regular_ds(lat_name, lon_name)
    x1 = x0.assign_coords({lon_name: x0[lon_name] + 1e-10})

    _, x1_aligned, _ = align_dims(x0, x1)

    np.testing.assert_array_equal(x1_aligned[lon_name].values, x0[lon_name].values)


def test_align_dims_snaps_curvilinear_dim_coords() -> None:
    """On a y/x grid with 2-D lat/lon, the 1-D y/x dim coords are snapped too."""
    from ml_evaluation.transformations import align_dims

    x0 = _grid_ds()
    x1 = x0.assign_coords(x=x0.x + 1e-10)

    _, x1_aligned, _ = align_dims(x0, x1)

    np.testing.assert_array_equal(x1_aligned.x.values, x0.x.values)
    # field arithmetic now aligns instead of producing an empty result
    assert (x1_aligned.tasmax - x0.tasmax).sizes["x"] == 4


def test_align_dims_mismatched_dim_coord_raises() -> None:
    """A y dim coord that clearly differs raises, even with matching lat/lon."""
    from ml_evaluation.transformations import align_dims

    x0 = _grid_ds()
    x1 = x0.assign_coords(y=x0.y + 10.0)
    with pytest.raises(ValueError, match="y coordinates don't match"):
        align_dims(x0, x1)


def test_align_dims_no_shared_horizontal_coords_raises() -> None:
    from ml_evaluation.transformations import align_dims

    with pytest.raises(ValueError, match="No shared horizontal coordinates"):
        align_dims(_regular_ds("lat", "lon"), _regular_ds("rlat", "rlon"))


def test_align_dims_mixed_cftime_datetime64() -> None:
    """A noleap cftime axis and a datetime64 axis are intersected, not crashed on."""
    from ml_evaluation.transformations import align_dims

    x0 = _regular_ds(
        "lat",
        "lon",
        times=xr.date_range("2040-02-27", periods=4, freq="D", calendar="noleap"),
    )  # Feb 27, Feb 28, Mar 1, Mar 2 (no Feb 29)
    x1 = _regular_ds(
        "lat",
        "lon",
        times=xr.date_range("2040-02-28", periods=5, freq="D", use_cftime=False),
    )  # Feb 28, Feb 29, Mar 1, Mar 2, Mar 3

    with pytest.warns(UserWarning, match="time steps differ"):
        x0_aligned, x1_aligned, _ = align_dims(x0, x1)

    expected = ["2040-02-28", "2040-03-01", "2040-03-02"]
    assert list(x0_aligned.time.dt.strftime("%Y-%m-%d").values) == expected
    assert x1_aligned.indexes["time"].equals(x0_aligned.indexes["time"])
    # x1 values follow their own timestamps (Feb 29 dropped)
    np.testing.assert_array_equal(
        x1_aligned.tasmax.values, x1.tasmax.isel(time=[0, 2, 3]).values
    )


def test_align_dims_no_common_times_raises() -> None:
    from ml_evaluation.transformations import align_dims

    x0 = _regular_ds("lat", "lon")
    x1 = _regular_ds(
        "lat", "lon", times=xr.date_range("2050-01-01", periods=5, freq="D")
    )
    with pytest.raises(ValueError, match="no overlapping time steps") as excinfo:
        align_dims(x0, x1)
    assert "times of day differ" not in str(excinfo.value)


def test_align_time_no_overlap_hints_time_of_day() -> None:
    """Same dates at different hours: the error points at the time-of-day convention."""
    from ml_evaluation.transformations import align_time

    x0 = _regular_ds("lat", "lon")  # 00:00
    x1 = _regular_ds(
        "lat",
        "lon",
        times=xr.date_range("2041-01-01T12:00", periods=5, freq="D"),
    )
    with pytest.raises(ValueError, match="times of day differ") as excinfo:
        align_time(x0, x1)
    assert "x0: 00:00:00, x1: 12:00:00" in str(excinfo.value)


def test_align_time_identical_times_no_warning() -> None:
    import warnings

    from ml_evaluation.transformations import align_time

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        align_time(_regular_ds("lat", "lon"), _regular_ds("lat", "lon"))


def test_align_time_partial_overlap_warning_contents() -> None:
    """The warning reports counts, the common period, gaps vs span, and 29 Feb."""
    from ml_evaluation.transformations import align_time

    # x0: 2040-02-26 .. 2040-03-03 (7 steps, with 29 Feb)
    x0 = _regular_ds(
        "lat",
        "lon",
        times=xr.date_range("2040-02-26", periods=7, freq="D", use_cftime=False),
    )
    # x1: noleap 2040-02-27 .. 2040-03-05 (8 steps, no 29 Feb)
    x1 = _regular_ds(
        "lat",
        "lon",
        times=xr.date_range("2040-02-27", periods=8, freq="D", calendar="noleap"),
    )

    with pytest.warns(UserWarning) as record:
        x0_aligned, x1_aligned = align_time(x0, x1)

    msg = str(record[0].message)
    assert "evaluating on 5 common steps (2040-02-27 to 2040-03-03)" in msg
    # x0 loses 26 Feb (outside) and 29 Feb (a gap inside the common period)
    assert (
        "x0: dropped 2 of 7 steps (1 inside the common period, e.g. 2040-02-29)" in msg
    )
    # x1 only loses its tail (4, 5 and 6 Mar)
    assert "x1: dropped 3 of 8 steps (all outside the common period)" in msg
    assert "1 dropped steps are 29 Feb" in msg
    assert "--align-leap-days" in msg
    assert x0_aligned.sizes["time"] == x1_aligned.sizes["time"] == 5


def test_align_time_span_mismatch_no_leap_hint() -> None:
    """Different spans only: no gap or 29 Feb hint."""
    from ml_evaluation.transformations import align_time

    x0 = _regular_ds("lat", "lon")  # 2041-01-01 .. 01-05
    x1 = _regular_ds(
        "lat", "lon", times=xr.date_range("2041-01-03", periods=5, freq="D")
    )
    with pytest.warns(UserWarning) as record:
        align_time(x0, x1)

    msg = str(record[0].message)
    assert "evaluating on 3 common steps (2041-01-03 to 2041-01-05)" in msg
    assert "x0: dropped 2 of 5 steps (all outside the common period)" in msg
    assert "x1: dropped 2 of 5 steps (all outside the common period)" in msg
    assert "inside the common period" not in msg
    assert "29 Feb" not in msg


def test_snap_grid_snaps_transposed_2d_coords() -> None:
    """A 2-D lat stored as (x, y) is compared by dim name and snapped, not skipped."""
    from ml_evaluation.evaluation.signal import snap_grid

    ref = _grid_ds()
    other = _grid_ds(transpose=True)
    other = other.assign_coords(lat=other.lat + 1e-10)
    assert other.lat.dims == ("x", "y")

    snapped = snap_grid(ref, other)

    xr.testing.assert_equal(snapped.lat.transpose("y", "x"), ref.lat)


def test_snap_grid_leaves_mismatched_coords() -> None:
    """snap_grid stays lenient: coords that differ beyond tolerance are left alone."""
    from ml_evaluation.evaluation.signal import snap_grid

    ref = _grid_ds()
    other = ref.assign_coords(lon=ref.lon + 5.0)

    snapped = snap_grid(ref, other)

    xr.testing.assert_equal(snapped.lon, other.lon)
