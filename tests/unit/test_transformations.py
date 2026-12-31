# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from ml_evaluation.metadata import VARIABLE_METADATA
from ml_evaluation.transformations import (
    CALENDAR_DAYS_PER_YEAR,
    align_calendar,
    canonicalize_units,
    convert_threshold_units,
    relabel_missing_leap_days,
)


def _daily_ds(start: str, end: str, calendar: str, **kwargs) -> xr.Dataset:
    """Daily ``temp`` series whose values are the day of the month."""
    times = xr.date_range(start, end, freq="D", calendar=calendar, **kwargs)
    return xr.Dataset(
        {"temp": (["time"], times.day.astype(float))}, coords={"time": times}
    )


def _dates(ds: xr.Dataset) -> list[str]:
    return list(ds.time.dt.strftime("%Y-%m-%d").values)


@pytest.mark.parametrize(
    ("cal_a", "cal_b", "target"),
    [
        ("standard", "noleap", "noleap"),
        ("standard", "360_day", "360_day"),
        ("noleap", "360_day", "360_day"),
        ("all_leap", "standard", "standard"),
    ],
)
@pytest.mark.parametrize("swap", [False, True])
def test_align_calendar_converts_to_shortest(
    cal_a: str, cal_b: str, target: str, swap: bool
) -> None:
    """Both datasets end up in the calendar with the fewest days per year."""
    x0 = _daily_ds("2020-01-01", "2020-12-30", cal_a, use_cftime=True)
    x1 = _daily_ds("2020-01-01", "2020-12-30", cal_b, use_cftime=True)
    if swap:
        x0, x1 = x1, x0

    x0_aligned, x1_aligned = align_calendar(x0, x1)

    # Converting to "standard" yields datetime64, reported as proleptic_gregorian
    days = CALENDAR_DAYS_PER_YEAR[target]
    assert CALENDAR_DAYS_PER_YEAR[x0_aligned.time.dt.calendar] == days
    assert CALENDAR_DAYS_PER_YEAR[x1_aligned.time.dt.calendar] == days
    # The dataset already in the target calendar is returned untouched
    untouched = x0 if x0.time.dt.calendar == target else x1
    result = x0_aligned if untouched is x0 else x1_aligned
    xr.testing.assert_identical(result, untouched)


def test_align_calendar_standard_to_noleap_drops_feb29() -> None:
    """A datetime64 (standard) axis loses 29 Feb; other values stay on their date."""
    x0 = _daily_ds("2020-02-27", "2020-03-02", "standard", use_cftime=False)
    x1 = _daily_ds("2020-02-27", "2020-03-02", "noleap")

    x0_aligned, _ = align_calendar(x0, x1)

    expected = ["2020-02-27", "2020-02-28", "2020-03-01", "2020-03-02"]
    assert _dates(x0_aligned) == expected
    np.testing.assert_array_equal(x0_aligned.temp.values, [27.0, 28.0, 1.0, 2.0])


@pytest.mark.parametrize(
    ("calendar", "use_cftime", "n_days"),
    [("standard", False, 366), ("noleap", True, 365)],
)
def test_align_calendar_daily_to_360_day_has_no_missing_days(
    calendar: str, use_cftime: bool, n_days: int
) -> None:
    """Daily data converted to 360_day (align_on="year") fills every 360-day date."""
    x0 = _daily_ds("2020-01-01", "2020-12-31", calendar, use_cftime=use_cftime)
    x1 = _daily_ds("2020-01-01", "2020-12-30", "360_day")
    assert x0.sizes["time"] == n_days

    x0_aligned, _ = align_calendar(x0, x1)

    assert x0_aligned.time.dt.calendar == "360_day"
    assert _dates(x0_aligned) == _dates(x1)
    # Days are dropped, never moved out of order or duplicated
    assert np.all(np.diff(x0_aligned.time.dt.dayofyear.values) == 1)


def test_align_calendar_warns_on_conversion() -> None:
    """The conversion warning names the datasets, the method and paired tests."""
    x0 = _daily_ds("2020-01-01", "2020-12-30", "360_day")
    x1 = _daily_ds("2020-01-01", "2020-12-31", "noleap")

    with pytest.warns(UserWarning) as record:
        align_calendar(x0, x1)

    assert len(record) == 1
    msg = str(record[0].message)
    assert "x1 was converted from the 'noleap' to the '360_day' calendar of x0" in msg
    assert "align_on='year': 5 of 365 time steps dropped" in msg
    assert "moved by up to 3 days" in msg
    assert "paired tests" in msg and "may not be suitable" in msg


def test_align_calendar_no_warning_without_conversion() -> None:
    import warnings

    x0 = _daily_ds("2020-02-27", "2020-03-02", "standard", use_cftime=True)
    x1 = _daily_ds("2020-02-27", "2020-03-02", "standard", use_cftime=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        align_calendar(x0, x1)


def test_align_calendar_monthly_to_360_day_keeps_dates() -> None:
    """Monthly stamps keep their day and month (align_on="date")."""
    times = xr.date_range("2020-01-01", periods=12, freq="MS", use_cftime=False)
    x0 = xr.Dataset({"temp": (["time"], np.arange(12.0))}, coords={"time": times})
    x1 = _daily_ds("2020-01-01", "2020-01-05", "360_day")

    x0_aligned, _ = align_calendar(x0, x1)

    assert x0_aligned.time.dt.calendar == "360_day"
    assert _dates(x0_aligned) == [f"2020-{m:02d}-01" for m in range(1, 13)]


@pytest.mark.parametrize(
    ("cal_a", "cal_b"),
    [("standard", "standard"), ("standard", "proleptic_gregorian")],
)
def test_align_calendar_same_length_unchanged(cal_a: str, cal_b: str) -> None:
    """Calendars of equal length (incl. cftime vs datetime64) are not converted."""
    x0 = _daily_ds("2020-02-27", "2020-03-02", cal_a, use_cftime=True)
    x1 = _daily_ds("2020-02-27", "2020-03-02", cal_b, use_cftime=False)

    x0_aligned, x1_aligned = align_calendar(x0, x1)

    xr.testing.assert_identical(x0_aligned, x0)
    xr.testing.assert_identical(x1_aligned, x1)


def test_align_calendar_without_time_unchanged() -> None:
    """Datasets without a time dimension (e.g. day-of-year thresholds) pass through."""
    x0 = xr.Dataset({"q": (["dayofyear"], np.arange(366.0))})
    x1 = _daily_ds("2020-01-01", "2020-01-05", "360_day")

    x0_aligned, x1_aligned = align_calendar(x0, x1)

    xr.testing.assert_identical(x0_aligned, x0)
    xr.testing.assert_identical(x1_aligned, x1)


def _drop_feb29(ds: xr.Dataset) -> xr.Dataset:
    return ds.sel(time=~((ds.time.dt.month == 2) & (ds.time.dt.day == 29)))


@pytest.mark.parametrize("calendar", ["standard", "gregorian", "julian"])
@pytest.mark.parametrize("use_cftime", [False, True])
def test_relabel_missing_leap_days_converts(calendar: str, use_cftime: bool) -> None:
    """A leap-day calendar with 29 Feb removed becomes noleap, values unchanged."""
    if calendar == "julian" and not use_cftime:
        pytest.skip("datetime64 is always proleptic_gregorian")
    ds = _drop_feb29(
        _daily_ds("2020-02-27", "2020-03-02", calendar, use_cftime=use_cftime)
    )

    relabelled = relabel_missing_leap_days(ds)

    assert relabelled.time.dt.calendar == "noleap"
    assert _dates(relabelled) == _dates(ds)
    np.testing.assert_array_equal(relabelled.temp.values, ds.temp.values)


@pytest.mark.parametrize(
    ("start", "end", "calendar", "drop"),
    [
        ("2020-02-27", "2020-03-02", "standard", False),  # 29 Feb present
        ("2021-02-27", "2021-03-02", "standard", True),  # not a leap year
        ("2020-03-01", "2020-03-05", "standard", True),  # 28 Feb not covered
        ("2020-02-27", "2020-03-02", "noleap", False),  # already noleap
        ("2020-02-27", "2020-03-02", "360_day", False),  # not a leap-day calendar
    ],
)
def test_relabel_missing_leap_days_unchanged(
    start: str, end: str, calendar: str, drop: bool
) -> None:
    ds = _daily_ds(start, end, calendar, use_cftime=True)
    if drop:
        ds = _drop_feb29(ds)
    xr.testing.assert_identical(relabel_missing_leap_days(ds), ds)


def test_relabel_missing_leap_days_mixed_years_unchanged() -> None:
    """29 Feb present in one leap year but not another: not relabelled."""
    ds = _daily_ds("2020-01-01", "2024-12-31", "standard", use_cftime=False)
    ds = ds.sel(time=ds.time != np.datetime64("2024-02-29"))
    xr.testing.assert_identical(relabel_missing_leap_days(ds), ds)


def test_align_calendar_standard_without_feb29() -> None:
    """A "standard" file with no 29 Feb is relabelled first, so no gap appears."""
    x0 = _drop_feb29(_daily_ds("2020-02-27", "2020-03-02", "standard"))
    x1 = _daily_ds("2020-02-27", "2020-03-02", "standard", use_cftime=False)

    x0_aligned, x1_aligned = align_calendar(x0, x1)

    assert x0_aligned.time.dt.calendar == x1_aligned.time.dt.calendar == "noleap"
    assert _dates(x0_aligned) == _dates(x1_aligned)


def test_align_dims_standard_vs_360_day() -> None:
    """Whole years of standard and 360_day data align with no step dropped."""
    from ml_evaluation.transformations import align_dims

    x0 = _regular_ds(
        "lat",
        "lon",
        times=xr.date_range("2040-01-01", "2041-12-31", freq="D", use_cftime=False),
    )
    x1 = _regular_ds(
        "lat",
        "lon",
        times=xr.date_range("2040-01-01", "2041-12-30", freq="D", calendar="360_day"),
    )

    with pytest.warns(UserWarning) as record:
        x0_aligned, x1_aligned, _ = align_dims(x0, x1)

    # A single warning, about the conversion; no "time steps differ" part
    assert len(record) == 1
    msg = str(record[0].message)
    assert "x0 was converted from the 'proleptic_gregorian' to the '360_day'" in msg
    assert "align_on='year': 11 of 731 time steps dropped" in msg
    assert "paired tests" in msg
    assert "time steps differ" not in msg
    assert x0_aligned.time.dt.calendar == x1_aligned.time.dt.calendar == "360_day"
    assert x0_aligned.sizes["time"] == x1_aligned.sizes["time"] == 720
    xr.testing.assert_identical(x1_aligned, x1)


def test_align_time_feb29_outside_common_period_no_leap_hint() -> None:
    """A 29 Feb lost only because the spans differ is not a calendar hint."""
    from ml_evaluation.transformations import align_time

    x0 = _regular_ds(
        "lat",
        "lon",
        times=xr.date_range("2040-02-20", periods=5, freq="D", use_cftime=False),
    )
    x1 = _regular_ds(
        "lat",
        "lon",
        times=xr.date_range("2040-02-20", "2040-03-01", freq="D", use_cftime=False),
    )
    with pytest.warns(UserWarning) as record:
        align_time(x0, x1)
    assert "29 Feb" not in str(record[0].message)


def _precip_ds(values_mmday: np.ndarray, units: str | None, flux: bool) -> xr.Dataset:
    """Build a small ``pr`` dataset, stored as a flux or in mm/day."""
    data = values_mmday / 86400.0 if flux else values_mmday
    attrs = {"long_name": "precipitation"}
    if units is not None:
        attrs["units"] = units
    return xr.Dataset({"pr": (["time"], data, attrs)})


# Daily precipitation in mm/day, including a NaN that must survive.
PR_MMDAY = np.array([0.0, 0.4, 5.0, 32.0, np.nan])
# Daily maximum temperature in degC, including a NaN that must survive.
TAS_DEGC = np.array([-5.0, 0.0, 12.5, 31.0, np.nan])


def _temp_ds(values_degc: np.ndarray, units: str | None, kelvin: bool) -> xr.Dataset:
    """Build a small ``tasmax`` dataset, stored in K or degC."""
    data = values_degc + 273.15 if kelvin else values_degc
    attrs = {"long_name": "temperature"}
    if units is not None:
        attrs["units"] = units
    return xr.Dataset({"tasmax": (["time"], data, attrs)})


@pytest.mark.parametrize("units", ["kg m-2 s-1", "kg/m2/s", " KG M-2 S-1 ", "mm s-1"])
def test_canonicalize_units_labelled_flux(units: str) -> None:
    out = canonicalize_units(_precip_ds(PR_MMDAY, units, flux=True), "pr")
    np.testing.assert_allclose(out["pr"].values, PR_MMDAY)
    assert out["pr"].attrs["units"] == "mm/day"
    assert out["pr"].attrs["long_name"] == "precipitation"


@pytest.mark.parametrize("units", ["mm/day", "mm day-1", "mm"])
def test_canonicalize_units_labelled_daily(units: str) -> None:
    out = canonicalize_units(_precip_ds(PR_MMDAY, units, flux=False), "pr")
    np.testing.assert_allclose(out["pr"].values, PR_MMDAY)
    assert out["pr"].attrs["units"] == "mm/day"


@pytest.mark.parametrize("units", ["degC", "celsius", "degrees_C"])
def test_canonicalize_units_labelled_celsius(units: str) -> None:
    out = canonicalize_units(_temp_ds(TAS_DEGC, units, kelvin=False), "tasmax")
    np.testing.assert_allclose(out["tasmax"].values, TAS_DEGC + 273.15)
    assert out["tasmax"].attrs["units"] == "K"
    assert out["tasmax"].attrs["long_name"] == "temperature"


def test_canonicalize_units_kelvin_unchanged() -> None:
    out = canonicalize_units(_temp_ds(TAS_DEGC, "K", kelvin=True), "tasmax")
    np.testing.assert_allclose(out["tasmax"].values, TAS_DEGC + 273.15)
    assert out["tasmax"].attrs["units"] == "K"


def test_canonicalize_units_celsius_label_on_any_variable() -> None:
    """A degC label is converted whatever the variable is called."""
    ds = xr.Dataset({"t2m": (["time"], np.array([1.0, 2.0]), {"units": "degC"})})
    out = canonicalize_units(ds, "t2m")
    np.testing.assert_allclose(out["t2m"].values, [274.15, 275.15])
    assert out["t2m"].attrs["units"] == "K"


def test_canonicalize_units_other_variables_untouched() -> None:
    ds = xr.Dataset({"zg500": (["time"], np.array([1.0, 2.0]), {"units": "m"})})
    assert canonicalize_units(ds, "zg500") is ds


def _var_ds(var: str, values: list[float], units: str | None) -> xr.Dataset:
    attrs = {} if units is None else {"units": units}
    return xr.Dataset({var: (["time"], np.array(values), attrs)})


@pytest.mark.parametrize(
    ("var", "units", "stored", "expected", "canonical"),
    [
        ("uas", "m s-1", [-10.0, 5.0], [-10.0, 5.0], "m s-1"),
        ("vas", "km h-1", [-36.0, 18.0], [-10.0, 5.0], "m s-1"),
        ("sfcWind", "knots", [0.0, 3600 / 1852], [0.0, 1.0], "m s-1"),
        ("psl", "Pa", [99000.0, 101000.0], [99000.0, 101000.0], "Pa"),
        ("psl", "hPa", [990.0, 1010.0], [99000.0, 101000.0], "Pa"),
        ("psl", "mbar", [990.0, 1010.0], [99000.0, 101000.0], "Pa"),
        ("psl", "kPa", [99.0, 101.0], [99000.0, 101000.0], "Pa"),
        ("hurs", "%", [5.0, 80.0], [5.0, 80.0], "%"),
        ("hurs", "1", [0.05, 0.8], [5.0, 80.0], "%"),
        ("rsds", "W m-2", [0.0, 300.0], [0.0, 300.0], "W m-2"),
        ("rsds", "J m-2", [0.0, 300.0 * 86400], [0.0, 300.0], "W m-2"),
        ("rlds", "MJ m-2 day-1", [17.28, 25.92], [200.0, 300.0], "W m-2"),
    ],
)
def test_canonicalize_units_labelled_other_variables(
    var: str,
    units: str,
    stored: list[float],
    expected: list[float],
    canonical: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = canonicalize_units(_var_ds(var, stored, units), var)
    np.testing.assert_allclose(out[var].values, expected)
    assert out[var].attrs["units"] == canonical
    assert "WARNING" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("var", "stored", "expected", "message"),
    [
        ("psl", [990.0, 1010.0], [99000.0, 101000.0], "suggests hPa"),
        ("psl", [99.0, 101.0], [99000.0, 101000.0], "suggests kPa"),
        ("hurs", [0.05, 1.02], [5.0, 102.0], "suggests a 0-1 fraction"),
        ("hurs", [2.0, 15.0], [2.0, 15.0], "suggests %"),
        ("rsds", [0.0, 300.0 * 86400], [0.0, 300.0], "suggests J m-2"),
        # says nothing: polar winter in W m-2, or a daily MJ m-2 total
        ("rsds", [0.0, 20.0], [0.0, 20.0], "assumed W m-2"),
        # wind is never inferred, however large
        ("uas", [-90.0, 70.0], [-90.0, 70.0], "assumed m s-1"),
    ],
)
def test_canonicalize_units_unlabelled_other_variables(
    var: str,
    stored: list[float],
    expected: list[float],
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = canonicalize_units(_var_ds(var, stored, None), var)
    np.testing.assert_allclose(out[var].values, expected)
    assert message in capsys.readouterr().out


@pytest.mark.parametrize(
    ("var", "units", "stored"),
    [
        ("psl", "Pa", [990.0, 1010.0]),
        ("hurs", "%", [0.05, 0.8]),
        ("rlds", "W m-2", [1.7e7, 2.6e7]),
    ],
)
def test_canonicalize_units_suspect_label_other_variables(
    var: str, units: str, stored: list[float], capsys: pytest.CaptureFixture[str]
) -> None:
    """A canonical label that does not fit the values is reported, not corrected."""
    out = canonicalize_units(_var_ds(var, stored, units), var)
    np.testing.assert_allclose(out[var].values, stored)
    assert "the units label may be wrong" in capsys.readouterr().out


@pytest.mark.parametrize("var", list(VARIABLE_METADATA))
def test_canonical_units_match_metadata(var: str) -> None:
    """Data are converted to the units the outputs are labelled with."""
    if var in ("dtr", "tasmax_tasmin"):
        pytest.skip("derived variable")
    units = VARIABLE_METADATA[var].units
    out = canonicalize_units(_var_ds(var, [1.0], units), var, check_values=False)
    canonical = "mm/day" if var == "pr" else units
    assert out[var].attrs["units"] == canonical
    np.testing.assert_allclose(out[var].values, [1.0])


@pytest.mark.parametrize(
    ("units", "stored", "expected"),
    [
        ("%", [50.0, 104.0], [50.0, 100.0]),
        ("1", [0.5, 1.04], [0.5, 1.0]),
        (None, [0.5, 1.04], [0.5, 1.0]),
        # wrong labels: % data are not flattened to 1, nor "%" overruled
        ("1", [50.0, 90.0], [50.0, 90.0]),
        ("%", [0.5, 1.04], [0.5, 1.04]),
    ],
)
def test_clip_humidity_in_stored_units(
    units: str | None, stored: list[float], expected: list[float]
) -> None:
    from ml_evaluation.cli import _clip_physical_bounds

    ds = _var_ds("hurs", stored, units)
    _clip_physical_bounds(ds, ("hurs",))
    np.testing.assert_allclose(ds["hurs"].values, expected)


@pytest.mark.parametrize(
    ("make", "var", "units", "stored", "expected", "warned"),
    [
        # labelled flux but holds mm/day: still multiplied by 86400, with a warning
        ("pr", "pr", "kg m-2 s-1", False, PR_MMDAY * 86400.0, True),
        # labelled mm/day but holds a flux: left unchanged, with a warning
        ("pr", "pr", "mm/day", True, PR_MMDAY / 86400.0, True),
        # labels that match the data: no warning
        ("pr", "pr", "kg m-2 s-1", True, PR_MMDAY, False),
        ("pr", "pr", "mm/day", False, PR_MMDAY, False),
        # labelled K but holds degC: left unchanged, with a warning
        ("tas", "tasmax", "K", False, TAS_DEGC, True),
        # labelled degC but holds K: still shifted, with a warning
        ("tas", "tasmax", "degC", True, TAS_DEGC + 2 * 273.15, True),
    ],
)
def test_canonicalize_units_trusts_label_and_warns(
    make: str,
    var: str,
    units: str,
    stored: bool,
    expected: np.ndarray,
    warned: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A recognised label is trusted; a suspect one is reported, not corrected."""
    if make == "pr":
        ds = _precip_ds(PR_MMDAY, units, flux=stored)
    else:
        ds = _temp_ds(TAS_DEGC, units, kelvin=stored)
    out = canonicalize_units(ds, var)
    np.testing.assert_allclose(out[var].values, expected)
    assert ("the units label may be wrong" in capsys.readouterr().out) == warned


@pytest.mark.parametrize("units", [None, "", "m/s"])
@pytest.mark.parametrize("flux", [True, False])
def test_canonicalize_units_unlabelled_pr_inferred(
    units: str | None, flux: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing or unrecognised pr label is inferred from the data, with a warning."""
    out = canonicalize_units(_precip_ds(PR_MMDAY, units, flux=flux), "pr")
    np.testing.assert_allclose(out["pr"].values, PR_MMDAY)
    assert out["pr"].attrs["units"] == "mm/day"
    expected = "kg m-2 s-1" if flux else "mm/day"
    assert f"suggests {expected}" in capsys.readouterr().out


@pytest.mark.parametrize("kelvin", [True, False])
def test_canonicalize_units_unlabelled_temperature_inferred(
    kelvin: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    out = canonicalize_units(_temp_ds(TAS_DEGC, None, kelvin=kelvin), "tasmax")
    np.testing.assert_allclose(out["tasmax"].values, TAS_DEGC + 273.15)
    assert out["tasmax"].attrs["units"] == "K"
    assert f"suggests {'K' if kelvin else 'degC'}" in capsys.readouterr().out


def test_canonicalize_units_uses_given_max(capsys: pytest.CaptureFixture[str]) -> None:
    """A precomputed maximum is used instead of reading the data."""
    out = canonicalize_units(
        _precip_ds(PR_MMDAY, None, flux=False), "pr", max_value=1e-4
    )
    np.testing.assert_allclose(out["pr"].values, PR_MMDAY * 86400.0)
    assert "suggests kg m-2 s-1" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("values", "units"), [(np.full(3, np.nan), None), (np.zeros(3), "furlongs")]
)
def test_canonicalize_units_uninformative_values_assumed_canonical(
    values: np.ndarray, units: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    """All-NaN or all-dry data without a usable label are taken as mm/day."""
    out = canonicalize_units(_precip_ds(values, units, flux=False), "pr")
    np.testing.assert_array_equal(out["pr"].values, values)
    assert out["pr"].attrs["units"] == "mm/day"
    assert "assumed mm/day" in capsys.readouterr().out


def test_canonicalize_units_without_checking_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """check_values=False goes by the label alone; no label means canonical."""
    flux = _precip_ds(PR_MMDAY, "kg m-2 s-1", flux=True)
    out = canonicalize_units(flux, "pr", check_values=False)
    np.testing.assert_allclose(out["pr"].values, PR_MMDAY)
    # a small unlabelled field is not mistaken for a flux
    small = _precip_ds(np.array([0.0, 0.2]), None, flux=False)
    out = canonicalize_units(small, "pr", check_values=False)
    np.testing.assert_allclose(out["pr"].values, [0.0, 0.2])
    assert out["pr"].attrs["units"] == "mm/day"
    assert "assumed mm/day" in capsys.readouterr().out


def test_canonicalize_units_relabels_flux_standard_name() -> None:
    ds = _precip_ds(PR_MMDAY, "kg m-2 s-1", flux=True)
    ds["pr"].attrs["standard_name"] = "precipitation_flux"
    out = canonicalize_units(ds, "pr")
    assert out["pr"].attrs["standard_name"] == "lwe_precipitation_rate"


def test_canonicalize_units_mismatched_pair_agree() -> None:
    target = canonicalize_units(_precip_ds(PR_MMDAY, "mm/day", False), "pr")
    prediction = canonicalize_units(_precip_ds(PR_MMDAY, None, True), "pr")
    np.testing.assert_allclose(target["pr"].values, prediction["pr"].values)


def test_canonicalize_units_does_not_modify_input() -> None:
    ds = _precip_ds(PR_MMDAY, "kg m-2 s-1", flux=True)
    canonicalize_units(ds, "pr")
    np.testing.assert_allclose(ds["pr"].values, PR_MMDAY / 86400.0)
    assert ds["pr"].attrs["units"] == "kg m-2 s-1"


@pytest.mark.parametrize(
    ("units", "expected"),
    [("mm/day", (1.0, 0.0)), ("K", (1.0, 273.15)), ("kg m-2 s-1", (1 / 86400, 0.0))],
)
def test_convert_threshold_units(units: str, expected: tuple[float, float]) -> None:
    ds = xr.Dataset({"v": (["time"], np.array([1.0]), {"units": units})})
    assert convert_threshold_units(ds, "v") == pytest.approx(expected)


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

    with pytest.warns(UserWarning) as record:
        x0_aligned, x1_aligned, _ = align_dims(x0, x1)

    # The calendar warning also lists the steps dropped afterwards
    assert len(record) == 1
    msg = str(record[0].message)
    assert msg.startswith("x1 was converted from the 'proleptic_gregorian'")
    assert "align_on='date': 1 of 5 time steps dropped" in msg
    assert "paired tests" in msg
    assert "time steps differ; evaluating on 3 common steps" in msg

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
    assert "one dataset may lack leap days" in msg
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


@pytest.mark.parametrize(
    ("var", "expected"),
    [("sfcWind", [0.0, 3.0]), ("uas", [-0.5, 3.0]), ("vas", [-0.5, 3.0])],
)
def test_clip_negative_wind_speed_only(var: str, expected: list[float]) -> None:
    """Wind speed cannot be negative, but the wind components can."""
    from ml_evaluation.cli import _clip_physical_bounds

    ds = _var_ds(var, [-0.5, 3.0], "m s-1")
    _clip_physical_bounds(ds, (var,))
    np.testing.assert_allclose(ds[var].values, expected)


def test_reference_and_prediction_clipped_alike(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unphysical values are clipped in x0 as in x1."""
    from ml_evaluation.cli import _load_and_prepare_univariate_pair

    values = np.full((3, 2, 2), 50.0)
    values[0], values[1] = -2.0, 104.0
    ds = xr.Dataset(
        {"hurs": (["time", "lat", "lon"], values, {"units": "%"})},
        coords={
            "time": xr.date_range("2001-01-01", periods=3),
            "lat": [0.0, 1.0],
            "lon": [0.0, 1.0],
        },
    )
    paths = [str(tmp_path / name) for name in ("x0.nc", "x1.nc")]
    for path in paths:
        ds.to_netcdf(path)
    x0, x1, *_ = _load_and_prepare_univariate_pair(
        paths[0], paths[1], "hurs", None, False
    )
    for out in (x0, x1):
        np.testing.assert_allclose(out["hurs"].values[:, 0, 0], [0.0, 100.0, 50.0])
    printed = capsys.readouterr().out
    assert "ref hurs has neg values" in printed
    assert "pred hurs has neg values" in printed


@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize(
    ("var", "units", "stored", "expected"),
    [
        # missing values are left out of the percentage
        (
            "sfcWind",
            "m s-1",
            [-0.5, 1.0, 2.0, 3.0, np.nan],
            ["clip to min 0.0 (25.00% of values, minimum -0.5 m s-1)"],
        ),
        (
            "hurs",
            "%",
            [-2.0, 104.0, 102.0, 50.0],
            [
                "clip to min 0.0 (25.00% of values, minimum -2 %)",
                "clip to max 100.0 (50.00% of values, maximum 104 %)",
            ],
        ),
        ("pr", None, [-1e-7] + [1.0] * 19999, ["(<0.01% of values, minimum -1e-07)"]),
        ("pr", "mm/day", [0.0, 5.0], []),
        ("pr", "mm/day", [np.nan, np.nan], []),
    ],
)
def test_clip_warning_reports_amount_and_extreme(
    var: str,
    units: str | None,
    stored: list[float],
    expected: list[str],
    use_dask: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from ml_evaluation.cli import _clip_physical_bounds

    ds = _var_ds(var, stored, units)
    if use_dask:
        ds = ds.chunk({"time": max(2, len(stored) // 4)})
    _clip_physical_bounds(ds, (var,))
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(expected)
    for line, text in zip(lines, expected):
        assert text in line
