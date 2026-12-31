# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, cast

import cftime
import numpy as np
import pandas as pd
import xarray as xr


# Horizontal dimension names, most specific convention first. A regular grid
# dimensioned by lat/lon (TROPICAL) matches the first pair; a rotated or
# otherwise curvilinear grid dimensioned by y/x with 2-D lat(y,x)/lon(y,x)
# coordinates (CORDEX-BENCH-ALPS) matches the second.
SPATIAL_DIM_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("lat", "lon"),
    ("latitude", "longitude"),
    ("y", "x"),
    ("rlat", "rlon"),
)


def spatial_dims(
    obj: xr.DataArray | xr.Dataset, var: str | None = None
) -> tuple[str, str]:
    """
    The two horizontal dimensions of a variable, whatever convention it uses.

    Resolution is done on the DIMENSIONS OF THE VARIABLE, never on coordinate
    names and never on ``Dataset.dims``. That distinction is what makes the
    common curvilinear layout unambiguous: a CORDEX file carries lat, lon, y
    and x all four as coordinates, but its data variables are dimensioned by
    (y, x) alone, with lat and lon as 2-D auxiliary coordinates over them. Only
    (y, x) can be reduced over, and only (y, x) is returned here.

    Passing a Dataset without ``var`` resolves against the dataset's dimensions
    and is therefore only safe when every variable shares one horizontal grid;
    prefer passing the DataArray, or the Dataset plus the variable name.

    Parameters
    ----------
    obj : xr.DataArray or xr.Dataset
        The object whose horizontal dims are wanted.
    var : str, optional
        Variable to resolve against when ``obj`` is a Dataset.

    Returns
    -------
    tuple of str
        The (vertical, horizontal) dimension names, e.g. ("lat", "lon") or
        ("y", "x").

    Raises
    ------
    ValueError
        If no candidate pair is present, or if several are and the trailing
        two dimensions do not settle which one carries the data.
    """
    if var is not None:
        obj = obj[var]
    dims = tuple(str(d) for d in obj.dims)
    dim_set = set(dims)

    matches = [pair for pair in SPATIAL_DIM_CANDIDATES if set(pair) <= dim_set]
    if not matches:
        raise ValueError(
            f"No horizontal dimensions found in {dims}; expected one of "
            f"{[list(p) for p in SPATIAL_DIM_CANDIDATES]}."
        )
    if len(matches) > 1:
        # Both conventions are dimensions of the same variable (rare). The
        # horizontal axes are the trailing two by convention -- if that picks
        # one of the candidates, trust it; otherwise refuse to guess.
        trailing = set(dims[-2:])
        trailing_matches = [pair for pair in matches if set(pair) == trailing]
        if len(trailing_matches) != 1:
            raise ValueError(
                f"Ambiguous horizontal dimensions in {dims}: "
                f"{[list(p) for p in matches]} all present."
            )
        return trailing_matches[0]
    return matches[0]


def spatial_dims_present(
    obj: xr.DataArray | xr.Dataset, var: str | None = None
) -> tuple[str, ...]:
    """
    Like :func:`spatial_dims`, but returns ``()`` instead of raising.

    For code that merely wants to reduce over the horizontal dims if there are
    any (spatial means over already-reduced metrics, chunk sizing, ...).
    """
    try:
        return spatial_dims(obj, var)
    except ValueError:
        return ()


# Mean days per year of each CF calendar, used to pick the calendar both
# datasets are converted to. Calendars of equal length are not converted.
CFCalendar = Literal[
    "360_day",
    "noleap",
    "365_day",
    "julian",
    "standard",
    "gregorian",
    "proleptic_gregorian",
    "all_leap",
    "366_day",
]
CALENDAR_DAYS_PER_YEAR: dict[str, float] = {
    "360_day": 360.0,
    "noleap": 365.0,
    "365_day": 365.0,
    "julian": 365.25,
    "standard": 365.2425,
    "gregorian": 365.2425,
    "proleptic_gregorian": 365.2425,
    "all_leap": 366.0,
    "366_day": 366.0,
}


def _time_calendar(dataset: xr.Dataset) -> str | None:
    """The calendar of ``dataset``'s decoded time axis, or None if it has none."""
    if "time" not in dataset.dims or dataset.sizes["time"] == 0:
        return None
    try:
        return str(dataset["time"].dt.calendar)
    except (AttributeError, TypeError):  # time not decoded as dates
        return None


# Calendars whose leap years have a 29 February.
LEAP_DAY_CALENDARS = frozenset(
    {"standard", "gregorian", "proleptic_gregorian", "julian"}
)


def relabel_missing_leap_days(
    dataset: xr.Dataset, source: str = "dataset"
) -> xr.Dataset:
    """
    Relabel a calendar with leap days as "noleap" if 29 February was removed.

    Some datasets are written on a 365-day year but carry "standard" (or
    "gregorian", "proleptic_gregorian", "julian") time stamps, so every leap
    year jumps from 28 February to 1 March. Left as they are, they would be
    treated as having gaps, and their day of year would shift by one after
    28 February in leap years.

    The dataset is converted to "noleap" when it has no 29 February at all
    and at least one leap year contains both 28 February and 1 March. Data
    values and dates are unchanged; only the calendar changes. Datasets with
    29 February in some leap years but not others are left as they are.

    Parameters
    ----------
    dataset : xr.Dataset
        Dataset with a ``time`` dimension.
    source : str, default "dataset"
        Name of the data source used in the message.

    Returns
    -------
    xr.Dataset
        ``dataset``, with a "noleap" calendar if 29 February was missing.
    """
    cal = _time_calendar(dataset)
    if cal not in LEAP_DAY_CALENDARS:
        return dataset
    times = dataset.indexes["time"]
    year = np.asarray(times.year)
    month = np.asarray(times.month)
    day = np.asarray(times.day)
    if np.any((month == 2) & (day == 29)):
        return dataset
    feb28 = set(year[(month == 2) & (day == 28)].tolist())
    mar1 = set(year[(month == 3) & (day == 1)].tolist())
    leap_years = sorted(y for y in feb28 & mar1 if cftime.is_leap_year(y, cal))
    if not leap_years:
        return dataset
    shown = ", ".join(str(y) for y in leap_years[:5])
    if len(leap_years) > 5:
        shown += ", ..."
    print(
        f"{source}: calendar is {cal!r} but there is no 29 February in leap "
        f"years ({shown}); treating it as 'noleap'"
    )
    return dataset.convert_calendar("noleap")


def _at_most_daily(dataset: xr.Dataset) -> bool:
    """Whether the median time step of ``dataset`` is one day or shorter."""
    times = dataset.indexes["time"]
    if len(times) < 2:
        return True
    steps = pd.to_timedelta(np.asarray(times[1:] - times[:-1]))
    return bool(steps.median() <= pd.Timedelta(days=1))


PAIRED_TESTS_CAVEAT = (
    "x0 and x1 use different calendars, so their time steps may not be the "
    "same days: paired tests and scores comparing x0 and x1 day by day "
    "(e.g. RMSE, correlation, paired significance tests) may not be suitable."
)


def _convert_calendars(
    x0_ds: xr.Dataset, x1_ds: xr.Dataset
) -> tuple[xr.Dataset, xr.Dataset, str | None]:
    """Do the work of :func:`align_calendar`; also return its warning text."""
    x0_ds = relabel_missing_leap_days(x0_ds, source="x0")
    x1_ds = relabel_missing_leap_days(x1_ds, source="x1")
    cal0, cal1 = _time_calendar(x0_ds), _time_calendar(x1_ds)
    if cal0 is None or cal1 is None:
        return x0_ds, x1_ds, None
    for cal in (cal0, cal1):
        if cal not in CALENDAR_DAYS_PER_YEAR:
            raise ValueError(
                f"Unknown calendar {cal!r}; expected one of "
                f"{sorted(CALENDAR_DAYS_PER_YEAR)}."
            )
    days0, days1 = CALENDAR_DAYS_PER_YEAR[cal0], CALENDAR_DAYS_PER_YEAR[cal1]
    if days0 == days1:
        return x0_ds, x1_ds, None
    if days0 < days1:
        target, name, other, source, ds = cal0, "x1", "x0", cal1, x1_ds
    else:
        target, name, other, source, ds = cal1, "x0", "x1", cal0, x0_ds
    align_on: Literal["year", "date"] = (
        "year" if target == "360_day" and _at_most_daily(ds) else "date"
    )
    n_before = ds.sizes["time"]
    ds = ds.convert_calendar(cast(CFCalendar, target), align_on=align_on)
    n_dropped = n_before - ds.sizes["time"]
    if align_on == "year":
        detail = (
            f"align_on='year': {n_dropped} of {n_before} time steps dropped, "
            "the remaining dates moved by up to 3 days"
        )
    else:
        detail = (
            f"align_on='date': {n_dropped} of {n_before} time steps dropped, "
            "the remaining dates unchanged"
        )
    message = (
        f"{name} was converted from the {source!r} to the {target!r} calendar "
        f"of {other} ({detail}). {PAIRED_TESTS_CAVEAT}"
    )
    if name == "x1":
        return x0_ds, ds, message
    return ds, x1_ds, message


def align_calendar(
    x0_ds: xr.Dataset, x1_ds: xr.Dataset
) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Convert x0_ds and x1_ds to the shorter of their two calendars.

    The calendar with the fewest days per year wins, so that no values have
    to be invented: "standard" and "noleap" become "noleap" (29 February is
    dropped, other dates are unchanged).

    Conversions to "360_day" of daily or sub-daily data use
    ``align_on="year"``: 5 days (6 in a leap year) spread evenly through the
    year are dropped, and the remaining days are mapped onto the 360-day year
    by their position in it, so every converted year has all 360 days and
    none is missing against a native 360-day dataset. Dates move by up to
    about 3 days. Coarser data (e.g. monthly) uses ``align_on="date"``
    instead, which keeps day and month and drops dates a 360-day year lacks,
    because ``"year"`` would move month-start stamps to the end of a month.

    Dates that exist in only one dataset afterwards are removed by
    :func:`align_time`.

    A conversion raises a ``UserWarning`` saying which dataset was converted,
    how, and how many time steps were dropped, and that paired tests may not
    be suitable, since datasets in different calendars are unlikely to be
    paired day by day.

    A dataset labelled with a leap-day calendar but holding no 29 February
    is first relabelled "noleap" (see :func:`relabel_missing_leap_days`).

    Calendars of the same length (e.g. "standard" and "proleptic_gregorian",
    or a cftime and a datetime64 axis) are left unchanged, as are datasets
    without a decoded ``time`` dimension.

    Parameters
    ----------
    x0_ds, x1_ds : xr.Dataset
        Datasets to align.

    Returns
    -------
    tuple of xr.Dataset
        ``(x0_ds, x1_ds)`` on a common calendar.

    Raises
    ------
    ValueError
        If a calendar is not a known CF calendar.
    """
    x0_ds, x1_ds, message = _convert_calendars(x0_ds, x1_ds)
    if message:
        warnings.warn(message, UserWarning, stacklevel=2)
    return x0_ds, x1_ds


# Precipitation ``units`` labels, lower case: fluxes and daily amounts
PRECIP_FLUX_UNITS: frozenset[str] = frozenset(
    {
        "kg m-2 s-1",
        "kg/m2/s",
        "kg m^-2 s^-1",
        "kg.m-2.s-1",
        "kg m**-2 s**-1",
        "mm/s",
        "mm s-1",
    }
)
PRECIP_DAILY_UNITS: frozenset[str] = frozenset(
    {"mm/day", "mm day-1", "mm d-1", "mm.day-1", "mm/d", "mm"}
)
# Temperature variables, and their ``units`` labels, lower case
TEMPERATURE_VARS: frozenset[str] = frozenset({"tas", "tasmax", "tasmin"})
TEMP_KELVIN_UNITS: frozenset[str] = frozenset(
    {"k", "degk", "kelvin", "degrees_k", "degree_k"}
)
TEMP_CELSIUS_UNITS: frozenset[str] = frozenset(
    {"degc", "c", "celsius", "degrees_c", "degree_c", "deg_c", "°c"}
)
# Labels of the other variables, lower case, by the kind of units they mean
WIND_VARS: frozenset[str] = frozenset({"uas", "vas", "sfcWind"})
RADIATION_VARS: frozenset[str] = frozenset({"rsds", "rlds"})
WIND_UNIT_LABELS: dict[str, frozenset[str]] = {
    "m/s": frozenset({"m s-1", "m/s", "m s^-1", "m.s-1", "m s**-1"}),
    "km/h": frozenset({"km h-1", "km/h", "km h^-1", "km.h-1", "km h**-1", "km/hr"}),
    "knots": frozenset({"kt", "kts", "knot", "knots"}),
}
PRESSURE_UNIT_LABELS: dict[str, frozenset[str]] = {
    "pa": frozenset({"pa", "pascal", "pascals"}),
    "hpa": frozenset({"hpa", "mbar", "mb", "millibar", "millibars"}),
    "kpa": frozenset({"kpa"}),
}
HUMIDITY_UNIT_LABELS: dict[str, frozenset[str]] = {
    "percent": frozenset({"%", "percent", "pct"}),
    "fraction": frozenset({"1", "fraction", "0-1", "dimensionless"}),
}
# J m-2 and MJ m-2 are taken as daily totals, as "mm" is for precipitation
RADIATION_UNIT_LABELS: dict[str, frozenset[str]] = {
    "flux": frozenset({"w m-2", "w/m2", "w/m^2", "w m^-2", "w.m-2", "w m**-2"}),
    "joules": frozenset(
        {"j m-2", "j/m2", "j/m^2", "j m^-2", "j m**-2", "j m-2 day-1", "j m-2 d-1"}
    ),
    "megajoules": frozenset(
        {"mj m-2", "mj/m2", "mj m**-2", "mj m-2 day-1", "mj m-2 d-1", "mj/m2/day"}
    ),
}
# Canonical units every command works in
PRECIP_CANONICAL_UNITS: str = "mm/day"
TEMP_CANONICAL_UNITS: str = "K"
WIND_CANONICAL_UNITS: str = "m s-1"
PRESSURE_CANONICAL_UNITS: str = "Pa"
HUMIDITY_CANONICAL_UNITS: str = "%"
RADIATION_CANONICAL_UNITS: str = "W m-2"

PrecipKind = Literal["flux", "daily"]
TempKind = Literal["kelvin", "celsius"]
_SECONDS_PER_DAY: float = 86400.0
_KELVIN_AT_0C: float = 273.15
# Maxima above this are taken as kelvin, below it as degC: near-surface air is
# never as cold as 100 K, nor as hot as 100 degC.
_TEMP_KELVIN_MIN_MAX: float = 100.0
# Maxima of relative humidity up to this are taken as a 0-1 fraction
_HUMIDITY_FRACTION_MAX: float = 1.5


def _label(units: object) -> str:
    """Normalise a ``units`` attribute for lookup (None -> "")."""
    return "" if units is None else str(units).strip().lower()


def precip_kind_from_label(units: object) -> PrecipKind | None:
    """
    Classify a ``pr`` ``units`` label as ``"flux"``, ``"daily"`` or None.

    None means the label is missing or not one of the recognised spellings
    (:data:`PRECIP_FLUX_UNITS`, :data:`PRECIP_DAILY_UNITS`).
    """
    label = _label(units)
    if label in PRECIP_FLUX_UNITS:
        return "flux"
    if label in PRECIP_DAILY_UNITS:
        return "daily"
    return None


def precip_kind_from_magnitude(max_value: float) -> PrecipKind | None:
    """
    Guess whether ``pr`` data are a flux or daily amounts from their maximum.

    Daily amounts (mm/day) reach well above 1 and fluxes (kg m-2 s-1) stay far
    below it. A maximum that is NaN, 0 (all dry) or exactly 1 says nothing,
    so None is returned.
    """
    if not max_value > 0 or max_value == 1:
        return None
    return "daily" if max_value > 1 else "flux"


def temp_kind_from_label(units: object) -> TempKind | None:
    """
    Classify a temperature ``units`` label as ``"kelvin"``, ``"celsius"`` or None.

    None means the label is missing or not one of the recognised spellings
    (:data:`TEMP_KELVIN_UNITS`, :data:`TEMP_CELSIUS_UNITS`).
    """
    label = _label(units)
    if label in TEMP_KELVIN_UNITS:
        return "kelvin"
    if label in TEMP_CELSIUS_UNITS:
        return "celsius"
    return None


def temp_kind_from_magnitude(max_value: float) -> TempKind | None:
    """
    Guess whether temperatures are in kelvin or degC from their maximum.

    A maximum above 100 is taken as kelvin, otherwise degC. A NaN maximum
    says nothing, so None is returned.
    """
    if np.isnan(max_value):
        return None
    return "kelvin" if max_value > _TEMP_KELVIN_MIN_MAX else "celsius"


def _kind_from_labels(
    labels: dict[str, frozenset[str]],
) -> Callable[[object], str | None]:
    """Build a function returning the kind whose labels include ``units``."""

    def kind_from_label(units: object) -> str | None:
        label = _label(units)
        return next((kind for kind, known in labels.items() if label in known), None)

    return kind_from_label


def pressure_kind_from_magnitude(max_value: float) -> str | None:
    """
    Guess whether sea level pressure is in Pa, hPa or kPa from its maximum.

    Sea level pressure is always close to 1000 hPa, so the three are far
    apart. A maximum near none of them says nothing, so None is returned.
    """
    for kind, pascals in (("pa", 1.0), ("hpa", 100.0), ("kpa", 1000.0)):
        if 80_000.0 <= max_value * pascals <= 120_000.0:
            return kind
    return None


def humidity_kind_from_magnitude(max_value: float) -> str | None:
    """
    Guess whether relative humidity is in % or a 0-1 fraction from its maximum.

    Fractions may slightly exceed 1 (supersaturation), while even desert air
    exceeds 1.5 % at some time. A maximum that is NaN or not above 0 says
    nothing, so None is returned.
    """
    if not max_value > 0:
        return None
    return "percent" if max_value > _HUMIDITY_FRACTION_MAX else "fraction"


def radiation_kind_from_magnitude(max_value: float) -> str | None:
    """
    Guess whether radiation is a W m-2 flux or a daily J m-2 total.

    Fluxes stay below about 1500 W m-2 and daily totals reach millions of
    J m-2. Low maxima (up to 60) may be a flux, e.g. in polar winter, or a
    daily MJ m-2 total, so None is returned for them, as for values in between.
    """
    if 60.0 < max_value <= 2000.0:
        return "flux"
    return "joules" if max_value > 1e5 else None


def humidity_upper_bound(units: object, max_value: float) -> float:
    """
    Saturation in the units relative humidity is stored in: 1 or 100.

    It is 1 only if the values look like a fraction and the label does not say
    otherwise, so data in % with a wrong label are not flattened to 1.
    """
    is_fraction = (
        humidity_kind_from_magnitude(max_value) == "fraction"
        and _HUMIDITY_RULE.kind_from_label(units) != "percent"
    )
    return 1.0 if is_fraction else 100.0


@dataclass(frozen=True)
class _UnitRule:
    """How one kind of variable is brought to its canonical units."""

    canonical: str
    canonical_kind: str
    kind_from_label: Callable[[object], str | None]
    # None if the magnitude cannot tell the units apart: values are then not read
    kind_from_magnitude: Callable[[float], str | None] | None
    # kind -> (scale, shift) to the canonical units, and how to name the kind
    convert: dict[str, tuple[float, float]]
    names: dict[str, str]


_PRECIP_RULE = _UnitRule(
    canonical=PRECIP_CANONICAL_UNITS,
    canonical_kind="daily",
    kind_from_label=precip_kind_from_label,
    kind_from_magnitude=precip_kind_from_magnitude,
    convert={"flux": (_SECONDS_PER_DAY, 0.0), "daily": (1.0, 0.0)},
    names={"flux": "kg m-2 s-1", "daily": "mm/day"},
)
_TEMP_RULE = _UnitRule(
    canonical=TEMP_CANONICAL_UNITS,
    canonical_kind="kelvin",
    kind_from_label=temp_kind_from_label,
    kind_from_magnitude=temp_kind_from_magnitude,
    convert={"kelvin": (1.0, 0.0), "celsius": (1.0, _KELVIN_AT_0C)},
    names={"kelvin": "K", "celsius": "degC"},
)
# m/s, km/h and knots overlap too much to be told apart by magnitude
_WIND_RULE = _UnitRule(
    canonical=WIND_CANONICAL_UNITS,
    canonical_kind="m/s",
    kind_from_label=_kind_from_labels(WIND_UNIT_LABELS),
    kind_from_magnitude=None,
    convert={"m/s": (1.0, 0.0), "km/h": (1 / 3.6, 0.0), "knots": (1852 / 3600, 0.0)},
    names={"m/s": "m s-1", "km/h": "km h-1", "knots": "knots"},
)
_PRESSURE_RULE = _UnitRule(
    canonical=PRESSURE_CANONICAL_UNITS,
    canonical_kind="pa",
    kind_from_label=_kind_from_labels(PRESSURE_UNIT_LABELS),
    kind_from_magnitude=pressure_kind_from_magnitude,
    convert={"pa": (1.0, 0.0), "hpa": (100.0, 0.0), "kpa": (1000.0, 0.0)},
    names={"pa": "Pa", "hpa": "hPa", "kpa": "kPa"},
)
_HUMIDITY_RULE = _UnitRule(
    canonical=HUMIDITY_CANONICAL_UNITS,
    canonical_kind="percent",
    kind_from_label=_kind_from_labels(HUMIDITY_UNIT_LABELS),
    kind_from_magnitude=humidity_kind_from_magnitude,
    convert={"percent": (1.0, 0.0), "fraction": (100.0, 0.0)},
    names={"percent": "%", "fraction": "a 0-1 fraction"},
)
_RADIATION_RULE = _UnitRule(
    canonical=RADIATION_CANONICAL_UNITS,
    canonical_kind="flux",
    kind_from_label=_kind_from_labels(RADIATION_UNIT_LABELS),
    kind_from_magnitude=radiation_kind_from_magnitude,
    convert={
        "flux": (1.0, 0.0),
        "joules": (1 / _SECONDS_PER_DAY, 0.0),
        "megajoules": (1e6 / _SECONDS_PER_DAY, 0.0),
    },
    names={
        "flux": "W m-2",
        "joules": "J m-2 (daily total)",
        "megajoules": "MJ m-2 (daily total)",
    },
)
_VARIABLE_RULES: dict[str, _UnitRule] = {
    "pr": _PRECIP_RULE,
    "psl": _PRESSURE_RULE,
    "hurs": _HUMIDITY_RULE,
    **dict.fromkeys(TEMPERATURE_VARS, _TEMP_RULE),
    **dict.fromkeys(WIND_VARS, _WIND_RULE),
    **dict.fromkeys(RADIATION_VARS, _RADIATION_RULE),
}


def _unit_rule(var: str, units: object) -> _UnitRule | None:
    """The rule for ``var``, or None if its units are left as they are."""
    if var in _VARIABLE_RULES:
        return _VARIABLE_RULES[var]
    return _TEMP_RULE if temp_kind_from_label(units) == "celsius" else None


def canonical_units_read_values(var: str) -> bool:
    """
    Whether :func:`canonicalize_units` reads the maximum of ``var``.

    Callers handling several datasets can compute those maxima together, in
    one pass, and pass them in as ``max_value``.
    """
    rule = _VARIABLE_RULES.get(var)
    return rule is not None and rule.kind_from_magnitude is not None


def units_label_recognised(var: str, units: object) -> bool:
    """Whether :func:`canonicalize_units` can convert ``var`` by its label alone."""
    rule = _unit_rule(var, units)
    return rule is not None and rule.kind_from_label(units) is not None


def suspect_units_label_message(
    name: str, var: str, units: object, max_value: float
) -> str | None:
    """
    Describe a ``units`` label that disagrees with the data's magnitude.

    Only variables whose units show in their magnitude are judged (not wind);
    missing or unrecognised labels, and data whose magnitude says nothing, are
    not. The label is still trusted by the caller; the message says so.

    Parameters
    ----------
    name : str
        How to name the data in the message (e.g. ``"x0 pr"``).
    var : str
        Variable name, which says which units to expect.
    units : object
        The ``units`` attribute, or None.
    max_value : float
        Maximum of the data.

    Returns
    -------
    str or None
        The warning to print, or None when the label looks right.
    """
    rule = _unit_rule(var, units)
    if rule is None or rule.kind_from_magnitude is None:
        return None
    kind = rule.kind_from_label(units)
    looks_like = rule.kind_from_magnitude(max_value)
    if kind is None or looks_like is None or looks_like == kind:
        return None
    return (
        f"WARNING: {name} is labelled '{units}', but its maximum "
        f"({max_value:.3g}) suggests {rule.names[looks_like]}: "
        "the units label may be wrong. The label is used as given and the "
        "data are not corrected."
    )


def canonicalize_units(
    ds: xr.Dataset,
    var: str,
    *,
    max_value: float | None = None,
    name: str | None = None,
    check_values: bool = True,
) -> xr.Dataset:
    """
    Convert ``var`` to the canonical units every command works in.

    Precipitation (``pr``) is converted to mm/day, temperature
    (:data:`TEMPERATURE_VARS`, or any other variable labelled in degC) to K,
    wind (:data:`WIND_VARS`) to m s-1, sea level pressure (``psl``) to Pa,
    relative humidity (``hurs``) to % and radiation (:data:`RADIATION_VARS`)
    to W m-2. Other variables are returned unchanged.

    The ``units`` attribute decides the conversion:

    - a recognised label is trusted. If the maximum of the data disagrees
      with it (see :func:`suspect_units_label_message`), a warning is
      printed, but the data are converted according to the label;
    - a missing or unrecognised label is inferred from the maximum of the
      data, with a warning (precipitation: above 1 is mm/day, below is a
      flux; temperature: above 100 is K, below is degC; for the others see
      the ``*_kind_from_magnitude`` functions). Data whose maximum says
      nothing (all NaN, or all dry), and wind, whose magnitude never does,
      are assumed to be in canonical units.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing ``var``.
    var : str
        Variable name.
    max_value : float or None, optional
        Maximum of ``ds[var]``, if already computed; otherwise it is computed
        here when needed.
    name : str or None, optional
        How to name the data in messages; defaults to ``'<var>'``.
    check_values : bool, optional
        If False the data are not read: a missing or unrecognised label is
        taken to mean canonical units, and labels are not judged. For data
        whose magnitude is no guide, such as a 10th-percentile precipitation
        threshold that is mostly zero.

    Returns
    -------
    xr.Dataset
        ``ds`` itself when there is nothing to do, otherwise a copy with
        ``var`` in canonical units and its ``units`` attribute set to them.
    """
    attrs = dict(ds[var].attrs)
    raw_units = attrs.get("units")
    rule = _unit_rule(var, raw_units)
    if rule is None:
        return ds
    name = name or f"'{var}'"
    kind = rule.kind_from_label(raw_units)

    if check_values and rule.kind_from_magnitude is not None:
        if max_value is None:
            max_value = float(ds[var].max())
        message = suspect_units_label_message(name, var, raw_units, max_value)
        if message:
            print(message)
        if kind is None:
            kind = rule.kind_from_magnitude(max_value)
            if kind is None:
                print(
                    f"WARNING: {name} has no recognised units label "
                    f"({raw_units!r}) and its values do not show its units; "
                    f"assumed {rule.canonical}"
                )
            else:
                print(
                    f"WARNING: {name} has no recognised units label "
                    f"({raw_units!r}); its maximum ({max_value:.3g}) suggests "
                    f"{rule.names[kind]}"
                )
    elif kind is None:
        print(
            f"WARNING: {name} has no recognised units label ({raw_units!r}); "
            f"assumed {rule.canonical}"
        )
    kind = kind or rule.canonical_kind

    scale, shift = rule.convert[kind]
    ds = ds.copy()
    if (scale, shift) != (1.0, 0.0):
        print(f"{name} converted from {rule.names[kind]} to {rule.canonical}")
        ds[var] = ds[var] * scale + shift
        if rule is _PRECIP_RULE and attrs.get("standard_name") == (
            "precipitation_flux"
        ):
            attrs["standard_name"] = "lwe_precipitation_rate"
    attrs["units"] = rule.canonical
    ds[var].attrs = attrs
    return ds


def convert_threshold_units(x0_ds, var):
    """
    Hardcoded index functions thresholds assume units:
    * Temperature in degC
    * Precipitation in mm/day
    Read in units of var in x0_ds and output conversions
    needed to apply to thresholds in index functions.

    After :func:`canonicalize_units` precipitation is in mm/day and
    temperature in K, so this gives ``(1, 0)`` and ``(1, 273.15)``. Other
    variables have no hardcoded thresholds and give ``(1, 0)``.

    Parameters
    ----------
    dataset : xr.Dataset
        The input xarray Dataset to be aligned.
    var : str
        Variable name

    Returns
    -------
    (float, float)

    """

    scale = 1.0
    shift = 0.0

    ds_units = x0_ds[var].attrs.get("units")

    if temp_kind_from_label(ds_units) == "kelvin":
        shift = +_KELVIN_AT_0C  # deg C threshold to K

    if precip_kind_from_label(ds_units) == "flux":
        scale = 1 / _SECONDS_PER_DAY  # mm/day threshold to kg m-2 s-1

    if isinstance(ds_units, type(None)):
        print(f"Warning: Units not detected for variable {var}")

    return scale, shift


def _snap_single_horizontal_coord(
    ref: xr.Dataset,
    other: xr.Dataset,
    coord_name: str,
    *,
    strict: bool,
) -> xr.Dataset:
    """
    Validate and optionally snap one shared horizontal coordinate on ``other``.

    Parameters
    ----------
    ref : xr.Dataset
        Reference dataset providing the target coordinate values.
    other : xr.Dataset
        Dataset whose coordinate is validated and snapped if within tolerance.
    coord_name : str
        Name of the shared horizontal coordinate.
    strict : bool
        If True, raise ``ValueError`` on dim, shape, or value mismatches.

    Returns
    -------
    xr.Dataset
        Updated ``other`` dataset with ``coord_name`` snapped when needed.
    """
    r, o = ref[coord_name], other[coord_name]
    if set(r.dims) != set(o.dims):
        if strict:
            raise ValueError(
                f"{coord_name} coordinate dims differ: {r.dims} vs {o.dims}"
            )
        return other
    o = o.transpose(*r.dims)
    if r.shape != o.shape:
        if strict:
            raise ValueError(
                f"{coord_name} coordinate shapes differ: {r.shape} vs {o.shape}"
            )
        return other
    if np.array_equal(r.values, o.values):
        return other
    if not np.allclose(r.values, o.values, equal_nan=True):
        if strict:
            raise ValueError(f"{coord_name} coordinates don't match")
        return other
    print(f"Warning: {coord_name} coordinates close but needed aligning")
    # xarray matches dims by name, so other's storage order is kept
    return other.assign_coords({coord_name: r})


def snap_horizontal_coords(
    ref: xr.Dataset, other: xr.Dataset, *, strict: bool = True
) -> xr.Dataset:
    """
    Check that ``other``'s horizontal coords match ``ref``'s, snapping them if close.

    Every name in :data:`SPATIAL_DIM_CANDIDATES` (lat/lon, latitude/longitude,
    y/x, rlat/rlon) that is a coordinate of both datasets is compared, 1-D
    dimension coordinates and 2-D auxiliary coordinates alike. Comparison is by
    dimension name, so a coordinate stored as (x, y) in ``other`` and (y, x) in
    ``ref`` is still compared, not skipped.

    Parameters
    ----------
    ref : xr.Dataset
        Reference dataset providing the target coordinates.
    other : xr.Dataset
        Dataset whose coordinates are checked and snapped to ``ref``'s.
    strict : bool, default True
        If True, raise on any mismatch (no shared horizontal coordinate,
        different dims or shapes, values not within tolerance). If False,
        skip mismatching coordinates and snap only those that are close.

    Returns
    -------
    xr.Dataset
        ``other`` with horizontal coords replaced by ``ref``'s where close.

    Raises
    ------
    ValueError
        If ``strict`` and the horizontal coordinates do not match.
    """
    names = [
        c
        for pair in SPATIAL_DIM_CANDIDATES
        for c in pair
        if c in ref.coords and c in other.coords
    ]
    if not names:
        if strict:
            raise ValueError(
                "No shared horizontal coordinates between "
                f"{list(ref.coords)} and {list(other.coords)}"
            )
        return other

    for c in names:
        other = _snap_single_horizontal_coord(ref, other, c, strict=strict)
    return other


def _describe_dropped(name: str, keys: np.ndarray, common: np.ndarray) -> str | None:
    """One warning line on the time steps of ``keys`` not in ``common``."""
    dropped = np.setdiff1d(keys, common)
    if dropped.size == 0:
        return None
    # ISO strings with 4-digit years sort chronologically
    inside = dropped[(dropped > common[0]) & (dropped < common[-1])]
    line = f"  {name}: dropped {dropped.size} of {keys.size} steps"
    if inside.size:
        examples = ", ".join(d[:10] for d in inside[:3])
        line += f" ({inside.size} inside the common period, e.g. {examples})"
    else:
        line += " (all outside the common period)"
    return line


def _time_overlap_message(k0: np.ndarray, k1: np.ndarray, common: np.ndarray) -> str:
    """Warning text for a partial overlap between the x0 and x1 time steps."""
    lines = [
        f"x0 and x1 time steps differ; evaluating on {common.size} common steps "
        f"({common[0][:10]} to {common[-1][:10]})."
    ]
    for name, keys in (("x0", k0), ("x1", k1)):
        line = _describe_dropped(name, keys, common)
        if line:
            lines.append(line)
    dropped = np.concatenate([np.setdiff1d(k0, common), np.setdiff1d(k1, common)])
    # Only 29 Feb gaps inside the common period point at a calendar mismatch
    inside = dropped[(dropped > common[0]) & (dropped < common[-1])]
    n_feb29 = sum(d[5:10] == "02-29" for d in inside)
    if n_feb29:
        lines.append(
            f"  {n_feb29} dropped steps are 29 Feb: one dataset may lack leap "
            "days while its time stamps use a calendar that has them."
        )
    return "\n".join(lines)


def _no_overlap_message(k0: np.ndarray, k1: np.ndarray) -> str:
    """Error text when x0 and x1 share no time step, with a time-of-day hint."""
    msg = (
        f"x0_ds ({k0[0][:10]} to {k0[-1][:10]}) and x1_ds "
        f"({k1[0][:10]} to {k1[-1][:10]}) have no overlapping time steps."
    )
    days0 = np.unique([k[:10] for k in k0])
    days1 = np.unique([k[:10] for k in k1])
    if np.intersect1d(days0, days1).size:
        msg += (
            f" The dates overlap but the times of day differ (x0: {k0[0][11:]}, "
            f"x1: {k1[0][11:]}); check the time-of-day convention."
        )
    return msg


def _intersect_times(
    x0_ds: xr.Dataset, x1_ds: xr.Dataset
) -> tuple[xr.Dataset, xr.Dataset, str | None]:
    """Do the work of :func:`align_time`; also return its warning text."""
    fmt = "%Y-%m-%dT%H:%M:%S"
    k0 = x0_ds["time"].dt.strftime(fmt).values
    k1 = x1_ds["time"].dt.strftime(fmt).values
    common, i0, i1 = np.intersect1d(k0, k1, return_indices=True)
    if common.size == 0:
        raise ValueError(_no_overlap_message(k0, k1))
    message = None
    if common.size < k0.size or common.size < k1.size:
        message = _time_overlap_message(k0, k1, common)
    if not np.array_equal(i0, np.arange(k0.size)):
        x0_ds = x0_ds.isel(time=i0)
    if not np.array_equal(i1, np.arange(k1.size)):
        x1_ds = x1_ds.isel(time=i1)
    if (
        type(x0_ds.indexes["time"]) is not type(x1_ds.indexes["time"])
        or x0_ds["time"].dt.calendar != x1_ds["time"].dt.calendar
    ):
        print(
            "Warning: time coordinate types/calendars differ; "
            "using x0_ds's time coordinate"
        )
        x1_ds = x1_ds.assign_coords(time=x0_ds["time"])
    return x0_ds, x1_ds, message


def align_time(x0_ds: xr.Dataset, x1_ds: xr.Dataset) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Subset both datasets to their common time steps, whatever the time type.

    Time steps are matched on their ISO timestamp string, so a cftime axis
    and a datetime64 axis can be intersected. When the two time indexes still
    differ in type or calendar afterwards, x1_ds is given x0_ds's time
    coordinate so that arithmetic between them aligns.

    If either dataset loses time steps, a ``UserWarning`` reports how many
    were dropped from each, the common period evaluated, whether dropped
    steps fall inside that period (gaps) or outside it (different spans),
    and flags dropped 29 Feb steps as a likely calendar mismatch.

    Parameters
    ----------
    x0_ds, x1_ds : xr.Dataset
        Datasets with a ``time`` dimension.

    Returns
    -------
    tuple of xr.Dataset
        ``(x0_ds, x1_ds)`` restricted to their common time steps.

    Raises
    ------
    ValueError
        If the datasets share no time step.
    """
    x0_ds, x1_ds, message = _intersect_times(x0_ds, x1_ds)
    if message:
        warnings.warn(message, UserWarning, stacklevel=2)
    return x0_ds, x1_ds


def _select_member_subset(x1_ds: xr.Dataset, member: int) -> xr.Dataset:
    """
    Subset ``x1_ds`` along its standardized ``member`` dimension.

    Computes the ensemble mean when ``member == -1`` or selects a single
    member by integer index, preserving ``member`` as a size-1 dimension.

    Parameters
    ----------
    x1_ds : xr.Dataset
        Dataset with a standardized ``member`` dimension.
    member : int
        Member index (``>= 0``) or ``-1`` for ensemble mean.

    Returns
    -------
    xr.Dataset
        Dataset subset along ``member`` with length 1.
    """
    if member == -1:
        x1_ds = x1_ds.mean(dim="member", keep_attrs=True)
        return x1_ds.expand_dims(member=["mean"])
    n_members = x1_ds.sizes["member"]
    if member < 0 or member >= n_members:
        raise IndexError(
            f"member index {member} out of bounds for dimension of size {n_members}"
        )
    return x1_ds.isel(member=[member])


def align_dims(
    x0_ds: xr.Dataset,
    x1_ds: xr.Dataset,
    member: int | None = None,
) -> tuple[xr.Dataset, xr.Dataset, str | None]:
    """
    Align x0_ds and x1_ds horizontally and in time, and detect a member dimension.

    - Verifies the horizontal coordinates match (exactly or within tolerance),
      whatever their naming convention (see :func:`snap_horizontal_coords`),
      and snaps x1_ds's coords to x0_ds's if they're only "close".
    - Converts both datasets to the shorter of their two calendars, e.g.
      "standard" and "360_day" to "360_day" (see :func:`align_calendar`).
      A conversion is reported in a single ``UserWarning``, which also
      lists any time steps dropped afterwards, in place of the separate
      "time steps differ" warning.
    - Subsets both datasets to their common time steps, so the returned
      datasets are time-aligned, even if one uses cftime and the other
      datetime64 (see :func:`align_time`).
    - Detects an extra "member"-like dimension in x1_ds relative to x0_ds
      and standardizes its coordinate/name to "member".
    - Optionally subsets x1_ds to a single member (by position), or
      collapses to the ensemble mean, while keeping "member" as a
      (length-1) dimension.

    Parameters
    ----------
    x0_ds : xr.Dataset
    x1_ds : xr.Dataset
    member : int, optional
        If provided, select from x1_ds's standardized "member" dimension
        after member detection, retaining "member" as a size-1 dimension
        rather than squeezing it out:
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        Ignored (with a warning) if x1_ds has no member dimension.

    Returns
    -------
    x0_ds : xr.Dataset
        Possibly converted to x1_ds's calendar and subset to the common
        time steps.
    x1_ds : xr.Dataset
        Possibly converted to x0_ds's calendar and subset to the common
        time steps, with coords aligned to x0_ds,
        member dimension standardized if present, and optionally reduced to
        a single member or ensemble mean (dimension retained).
    member_dim : str or None
        Name of the standardized member dimension in x1_ds, if any.
    """
    x1_ds = snap_horizontal_coords(x0_ds, x1_ds, strict=True)

    # Align calendars, then time steps: subset both datasets to their common times
    if "time" in x0_ds.dims and "time" in x1_ds.dims:
        # One warning: a calendar conversion, with any time steps dropped
        # afterwards, replaces the "time steps differ" warning
        x0_ds, x1_ds, calendar_msg = _convert_calendars(x0_ds, x1_ds)
        x0_ds, x1_ds, overlap_msg = _intersect_times(x0_ds, x1_ds)
        message = "\n".join(m for m in (calendar_msg, overlap_msg) if m)
        if message:
            warnings.warn(message, UserWarning, stacklevel=2)

    member_dim: str | None = None
    x0_dims = set(x0_ds.dims)
    x1_dims = set(x1_ds.dims)
    extra_dim = x1_dims - x0_dims
    if len(extra_dim) > 1:
        raise ValueError(
            f"Error: can't handle x1 dims {x1_dims} with more than "
            f"one extra dim than x0 dims {x0_dims}"
        )
    if len(extra_dim) == 1:
        raw_member_dim = str(next(iter(extra_dim)))
        x1_ds = ensure_member_coords(x1_ds, dim=raw_member_dim, new_name="member")
        member_dim = "member"
        if member is not None:
            x1_ds = _select_member_subset(x1_ds, member)
    elif member is not None:
        print(
            "Warning: 'member' argument was given but x1_ds has no "
            "member dimension to select from"
        )

    return x0_ds, x1_ds, member_dim


def ensure_member_coords(ds, dim="ensemble", labels=None, new_name="member"):
    """
    Check if `dim` has real coordinates on ds; assign default ones if not.
    Then rename the dimension (and its coordinate) to `new_name`.

    Parameters
    ----------
    ds : xarray.Dataset or DataArray
    dim : str
        Name of the dimension to check.
    labels : list-like, optional
        Coordinate values to assign if missing. Defaults to
        [0, 1, 2, ...] based on the dimension size.
    new_name : str, optional
        New name to give the dimension after assigning coordinates.
        Set to None to skip renaming.
    """
    if dim not in ds.dims:
        print(
            f"WARNING: '{dim}' is not a dimension of this dataset. Return dataset unchanged."
        )
        return ds

    # A dimension has "real" coordinates only if it appears in ds.coords
    if dim in ds.coords:
        print(f"'{dim}' already has coordinates: {ds.coords[dim].values}")
    else:
        size = ds.sizes[dim]
        if labels is None:
            labels = list(range(size))
        else:
            if len(labels) != size:
                raise ValueError(
                    f"Length of labels ({len(labels)}) does not match "
                    f"size of '{dim}' ({size})"
                )

        print(f"'{dim}' has no coordinates - assigning: {labels}")
        ds = ds.assign_coords({dim: labels})

    # Rename the dimension (and its coordinate, since they share the name)
    if new_name is not None and dim in ds.dims and dim != new_name:
        print(f"Renaming dimension '{dim}' -> '{new_name}'")
        ds = ds.rename({dim: new_name})

    return ds
