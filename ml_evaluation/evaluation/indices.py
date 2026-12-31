# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

# NOTE: This module contains third-party code distributed under the MIT License.
# Each third-party function is marked with an SPDX header immediately above its
# definition. Full copyright notices and license texts are in
# THIRD_PARTY_NOTICES.md (the project's own license is in LICENSE).

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import timedelta
import operator
from typing import TypeVar

import numpy as np
import xarray as xr

from ml_evaluation.transformations import LEAP_DAY_CALENDARS, spatial_dims

from ml_evaluation.evaluation.utils import (
    filter_by_monthseason,
    period_day_counts,
    ann_max_spell,
    ann_spell_days,
)

_TIME_YEAR: str = "time.year"
_FREQ_DJF: str = "1YE-FEB"
_RELATION_OPS: dict[
    str, Callable[[xr.DataArray, xr.Dataset | xr.DataArray | int | float], xr.DataArray]
] = {
    "gt": operator.gt,
    "ge": operator.ge,
    "lt": operator.lt,
    "le": operator.le,
    "eq": operator.eq,
    "ne": operator.ne,
}
_RELATION_FALLBACK_MSG: str = "['gt', 'ge', 'lt', 'le', 'eq', 'ne'] so default to 'gt'"


# SPDX-FileCopyrightText: 2026 CORDEX
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 1.
def mean(x: xr.Dataset, var: str, season: str | None = None) -> xr.Dataset:
    """
    Compute the mean of a variable in a dataset over the time dimension.

    Filters the dataset by season or month if specified, before computing
    the mean.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the target variable.
    var : str
        Variable name to compute the mean for.
    season : str | None, optional
        Season or Month standard name to filter before computing the mean.

    Returns
    -------
    xr.Dataset
        Mean of the input data over time.
    """
    x_filtered = filter_by_monthseason(x, season)
    da = x_filtered[[var]]
    result = da.mean(dim="time", skipna=True)
    return result


def season_quantile(
    x: xr.Dataset,
    var: str,
    q: float,
    season: str | None = None,
    wet_threshold: float | None = None,
    pool_dim: str | None = None,
) -> xr.Dataset:
    """
    Compute the specified time quantile of a variable in a dataset.

    Filters the dataset by season or month if specified, before computing
    the quantile.

    Also option for precip to first ignore values below wet_threshold.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the target variable.
    var : str
        Variable name to compute the quantile for.
    q : float
        Quantile value in the interval [0, 1].
    season : str | None, optional
        Season or Month standard name to filter before computing the quantile.
    wet_threshold : float | None
        Precipitation threshold to qualify as a wet day e.g. 1mm/day.
    pool_dim : str | None, optional
        Extra dimension (e.g. ensemble ``"member"``) to pool into the quantile,
        giving one quantile shared by all members. If None (default), or if
        the dimension is absent, any such dimension is kept and the quantile
        is computed separately along it.

    Returns
    -------
    xr.Dataset
        Quantile of the input data.
    """
    x_filtered = filter_by_monthseason(x, season)
    da = x_filtered[[var]]

    if wet_threshold is not None:
        da = da.where(da >= wet_threshold)

    quantile_dims = ["time"]
    if pool_dim is not None:
        if pool_dim in da.dims:
            quantile_dims.append(pool_dim)
        else:
            print(
                f"WARNING: pool_dim='{pool_dim}' is not a dimension of the "
                "dataset, so nothing is pooled."
            )

    result = da.quantile(q, dim=tuple(quantile_dims), skipna=True)
    if "quantile" in result.dims:
        result = result.sel(quantile=q)
    return result


def season_std(x: xr.Dataset, var: str, season: str | None = None) -> xr.Dataset:
    """
    Compute the standard deviation of a variable along time, per grid point.

    Filters the dataset by season or month if specified, then takes the spread of
    the values themselves -- the *daily* variability, unlike
    :func:`interannual_var`, which averages each year away first.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the target variable.
    var : str
        Variable name to compute the standard deviation for.
    season : str | None, optional
        Season or Month standard name to filter before computing the spread.

    Returns
    -------
    xr.Dataset
        Standard deviation along the time dimension.
    """
    x_filtered = filter_by_monthseason(x, season)
    return x_filtered[[var]].std("time", skipna=True)


# Input bytes per Dask block in calday_quantile. A task needs several times its
# block size (day-window copies), and small blocks share out evenly between
# workers, so blocks are smaller than Dask's default of 128 MiB.
_CALDAY_BLOCK_SIZE: str = "16MiB"


def calday_quantile(
    x: xr.Dataset,
    var: str,
    q: float | Sequence[float],
    padding: int = 2,
    pool_dim: str | None = None,
) -> xr.Dataset:
    """
    Compute a calendar-day quantile using a moving day-window.

    For each day of year, the quantile is taken over all years and over a
    window of +/- ``padding`` days around that day. The window follows the
    dates: days missing from ``x`` (gaps, or before the first and after the
    last time step) add nothing to it, and it does not wrap from the end of
    the record to the start.

    If ``x`` is on a calendar with leap days ("standard", "gregorian",
    "proleptic_gregorian", "julian"), 29 February is dropped and the
    quantiles are computed on a 365-day ("noleap") year, so every day of year
    has the same sample size and the same calendar date in every year. The
    result is then put back on a 366-day leap-year layout, with 29 February
    (day 60) given the 28 February value. Look it up on a time axis with
    :func:`threshold_dayofyear`, which maps 1 March to 31 December of
    non-leap years onto days 61-366. Other calendars ("noleap", "360_day",
    "all_leap", ...) are used as they are.

    Dask input gives a lazy result. It is rechunked so that each block holds
    the whole time series (and all pooled members) of a patch of grid points,
    and each block is one task.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the daily variable.
    var : str
        Name of the daily variable.
    q : float | Sequence[float]
        Quantile to compute (0-1), or several quantiles. Several quantiles
        are computed in one pass, which takes about the same time as one,
        so ask for them together rather than one call each.
    padding : int, default 2
        Half-width of the day-window (window length is ``2 * padding + 1``).
    pool_dim : str | None, optional
        Extra dimension (e.g. ensemble ``"member"``) to pool into the quantile,
        giving one threshold shared by all members. If None (default), or if
        the dimension is absent, any such dimension is kept and the threshold
        is computed separately along it.

    Returns
    -------
    xr.Dataset
        Quantile field with a ``dayofyear`` dimension: 1-366 for calendars
        with leap days, else the length of the input calendar's year. For a
        single ``q`` it has a scalar ``quantile`` coordinate; for a sequence,
        a ``quantile`` dimension in the order given.
    """
    if pool_dim is not None and pool_dim not in x[var].dims:
        print(
            f"WARNING: pool_dim='{pool_dim}' is not a dimension of the "
            "dataset, so nothing is pooled."
        )
        pool_dim = None

    if x[var].chunks is not None:
        return _calday_quantile_dask(x, var, q, padding, pool_dim)
    return _calday_quantile_numpy(x, var, q, padding, pool_dim)


def _calday_quantile_dask(
    x: xr.Dataset,
    var: str,
    q: float | Sequence[float],
    padding: int,
    pool_dim: str | None,
) -> xr.Dataset:
    """
    Lazy :func:`calday_quantile`: one task per block of grid points.

    Building the day-window and the day-of-year groups out of Dask operations
    makes tens of thousands of tasks. Grid points are independent, so
    :func:`_calday_quantile_numpy` is run on whole blocks instead.
    """
    import dask

    da = x[var]
    core_dims = ["time"] if pool_dim is None else ["time", pool_dim]
    with dask.config.set({"array.chunk-size": _CALDAY_BLOCK_SIZE}):
        blocks = da.variable.chunk(
            {d: -1 if d in core_dims else "auto" for d in da.dims}
        ).chunksizes
    da = da.chunk(blocks)  # explicit sizes, so 2-D coordinates get the same

    # Layout of the result (dims, dtype, coordinates, attributes) from a
    # single grid point of zeros, so no data are read
    point = x[[var]].isel({d: [0] for d in da.dims if d not in core_dims})
    point[var] = point[var].copy(data=np.zeros(point[var].shape, dtype=da.dtype))
    layout = _calday_quantile_numpy(point, var, q, padding, pool_dim)
    out_dims = [d for d in layout[var].dims if d not in da.dims]

    dtype = layout[var].dtype
    time = da["time"]

    def _block(values: np.ndarray) -> np.ndarray:
        """Quantiles of one block, with the core dims last."""
        block_dims = [f"_dim{i}" for i in range(values.ndim - len(core_dims))]
        block = xr.Dataset(
            {var: ([*block_dims, *core_dims], values)},
            coords={"time": time.variable},
        )
        res = _calday_quantile_numpy(block, var, q, padding, pool_dim)[var]
        # np.nanquantile returns float32 when the first grid point is all NaN
        # (e.g. sea), so cast to give every block the same dtype
        return res.transpose(*block_dims, *out_dims).values.astype(dtype, copy=False)

    result = xr.apply_ufunc(
        _block,
        da,
        input_core_dims=[core_dims],
        output_core_dims=[out_dims],
        dask="parallelized",
        output_dtypes=[dtype],
        dask_gufunc_kwargs={"output_sizes": {d: layout.sizes[d] for d in out_dims}},
    )
    result = result.transpose(*layout[var].dims).assign_coords(
        {c: layout[c] for c in ("dayofyear", "quantile") if c in layout.coords}
    )
    result = result.drop_vars([c for c in result.coords if c not in layout.coords])
    result.attrs = layout[var].attrs
    return result.to_dataset(name=var).assign_attrs(layout.attrs)


def _calday_quantile_numpy(
    x: xr.Dataset,
    var: str,
    q: float | Sequence[float],
    padding: int,
    pool_dim: str | None,
) -> xr.Dataset:
    """In-memory :func:`calday_quantile`; ``pool_dim`` must exist if given."""
    has_leap_days = str(x["time"].dt.calendar) in LEAP_DAY_CALENDARS
    if has_leap_days:
        x = x.convert_calendar("noleap")

    da = x[[var]]
    # The day-window is built by shifting along the time axis by position, so
    # missing days (e.g. a dropped month, or the months between seasons) are
    # filled with NaN first, and ``padding`` NaN days are added at each end so
    # the shift cannot wrap the last days of the record onto the first.
    # Otherwise the window would take days far from the target day. Only the
    # original time steps are kept afterwards, so thresholds are still only
    # computed for days with data.
    da_full = _fill_daily_gaps(da, pad=padding)
    # Private name for the day-window dimension so it cannot clash with an
    # existing ensemble "member" dimension (which is kept, giving per-member
    # thresholds).
    window_dim = "_calday_window"
    n_window = padding * 2 + 1
    center = n_window // 2  # = 2
    shifts = [i - center for i in range(n_window)]  # [-2, -1, 0, 1, 2]
    windows = [
        da_full.roll(time=s, roll_coords=False).sel(time=da["time"]) for s in shifts
    ]
    da_windows = xr.concat(windows, dim=window_dim)

    quantile_dims = [window_dim, "time"]
    if pool_dim is not None:
        quantile_dims.append(pool_dim)

    # Group by calendar day-of-year, then take the quantile over the
    # day-window, time (all years) and any pooled dimension
    result = da_windows.groupby("time.dayofyear").quantile(
        q, dim=tuple(quantile_dims), skipna=True
    )

    if "quantile" in result.dims and np.ndim(q) == 0:
        result = result.sel(quantile=q)
    if has_leap_days:
        result = _noleap_to_leap_dayofyear(result)
    return result


_XarrayT = TypeVar("_XarrayT", xr.Dataset, xr.DataArray)


def _fill_daily_gaps(x: _XarrayT, pad: int = 0) -> _XarrayT:
    """
    Reindex ``x`` onto a continuous daily time axis, filling missing days with NaN.

    The axis runs, on ``x``'s own calendar, from ``pad`` days before its
    first time step to ``pad`` days after its last. If ``x`` already has
    every day of that axis, it is returned unchanged. If its time steps do
    not all fall on that daily axis (e.g. not daily data, or times of day
    that vary), a warning is printed and ``x`` is returned unchanged.
    """
    time = x.indexes["time"]
    if time.size == 0:
        return x
    use_cftime = isinstance(time, xr.CFTimeIndex)
    full = xr.date_range(
        start=time[0] - timedelta(days=pad),
        end=time[-1] + timedelta(days=pad),
        freq="D",
        calendar=str(x["time"].dt.calendar),
        use_cftime=use_cftime,
    )
    if full.size == time.size:
        return x
    if not time.isin(full).all():
        print(
            "WARNING: the time axis is not on a regular daily grid, so missing "
            "days are not filled; the day-window may reach across gaps and "
            "wrap from the end of the record to the start."
        )
        return x
    return x.reindex(time=full)


# Day of year of 28 February
_FEB28_DOY: int = 59


def _noleap_to_leap_dayofyear(result: _XarrayT) -> _XarrayT:
    """
    Put a 365-day ("noleap") day-of-year field onto a 366-day leap-year layout.

    Days 1-59 (to 28 February) are kept, 29 February (day 60) takes the
    28 February value and days 60-365 move to 61-366. Days with no data
    (input shorter than a year) are NaN, so the result always has 366 days.
    """
    leap_doy = np.arange(1, 367)
    noleap_doy = np.where(
        leap_doy <= _FEB28_DOY + 1, np.minimum(leap_doy, _FEB28_DOY), leap_doy - 1
    )
    out = result.reindex(dayofyear=noleap_doy)
    return out.assign_coords(dayofyear=leap_doy)


def threshold_dayofyear(
    time: xr.DataArray, threshold: xr.Dataset | xr.DataArray
) -> xr.DataArray:
    """
    Day of year of each time step, for looking up a day-of-year threshold.

    A threshold with 366 days of year from :func:`calday_quantile` is laid
    out as a leap year. Days from 1 March onwards in years without 29
    February (non-leap years, and every year of a "noleap" calendar) are
    therefore moved up by one, so that each date gets the threshold of the
    same calendar date. Any other threshold is looked up by the plain day of
    year.

    Parameters
    ----------
    time : xr.DataArray
        Time coordinate of the data.
    threshold : xr.Dataset | xr.DataArray
        Threshold with a ``dayofyear`` dimension.

    Returns
    -------
    xr.DataArray
        Day of year along ``time``, to pass to ``threshold.sel(dayofyear=...)``.
    """
    doy = time.dt.dayofyear
    if threshold.sizes["dayofyear"] != 366:
        return doy
    shift = (doy > _FEB28_DOY) & ~time.dt.is_leap_year
    return doy + shift.astype(doy.dtype)


# Threshold lengths (days of year) that can be looked up on each calendar
# with :func:`threshold_dayofyear`; the first is the one converted to.
_THRESHOLD_DAYS_FOR_CALENDAR: dict[str, tuple[int, ...]] = {
    **{cal: (366,) for cal in LEAP_DAY_CALENDARS},
    "all_leap": (366,),
    "366_day": (366,),
    "noleap": (365, 366),
    "365_day": (365, 366),
    "360_day": (360,),
}

# Calendar implied by the length of a day-of-year threshold
_THRESHOLD_CALENDAR_BY_DAYS: dict[int, str] = {
    366: "366-day (leap-year layout)",
    365: "noleap",
    360: "360_day",
}


def _resample_dayofyear(threshold: _XarrayT, n_target: int) -> _XarrayT:
    """
    Map a day-of-year threshold onto a year of ``n_target`` days by year fraction.

    Each target day takes the value of the source day covering the middle of
    the same fraction of the year, as ``convert_calendar(align_on="year")``
    does for dates: e.g. from 365 to 360 days five days are dropped, from 360
    to 365 days five are repeated, spread through the year.
    """
    n_src = threshold.sizes["dayofyear"]
    target_doy = np.arange(1, n_target + 1)
    src_idx = np.floor((target_doy - 0.5) * n_src / n_target).astype(int)
    out = threshold.isel(dayofyear=np.clip(src_idx, 0, n_src - 1))
    return out.assign_coords(dayofyear=target_doy)


def threshold_nan_days(
    threshold: xr.Dataset | xr.DataArray,
    time: xr.DataArray,
    var: str | None = None,
) -> tuple[np.ndarray, int]:
    """
    Days of year that the data on ``time`` needs but the threshold has as all NaN.

    A day counts when the threshold is NaN at every point of every other
    dimension (the whole lat/lon grid, and every member if it has one), as
    for days missing from the data :func:`calday_quantile` was computed on.
    Comparisons against such a day are False, so no events are counted on
    it. Days are looked up as in :func:`threshold_dayofyear`; days absent
    from the threshold's ``dayofyear`` coordinate are not reported here.

    Parameters
    ----------
    threshold : xr.Dataset | xr.DataArray
        Threshold with a ``dayofyear`` dimension.
    time : xr.DataArray
        Time coordinate of the data (already filtered to any season used).
    var : str | None, optional
        Variable to check when ``threshold`` is a Dataset; default: all of
        its variables that have a ``dayofyear`` dimension, a day counting
        only if it is all NaN in every one of them.

    Returns
    -------
    tuple[np.ndarray, int]
        The sorted days of year (threshold numbering) that are all NaN and
        needed, and the number of time steps of the data that fall on them.
    """
    if "dayofyear" not in threshold.dims or time.size == 0:
        return np.array([], dtype=int), 0
    nan_days = _all_nan_days(threshold, var)
    if nan_days.size == 0:
        return nan_days, 0

    needed = np.asarray(threshold_dayofyear(time, threshold).values)
    hit = np.isin(needed, nan_days)
    return np.unique(needed[hit]).astype(int), int(hit.sum())


def _all_nan_days(
    threshold: xr.Dataset | xr.DataArray, var: str | None = None
) -> np.ndarray:
    """
    Days of year on which ``threshold`` is NaN at every point.

    "Every point" means every element of every dimension other than
    ``dayofyear`` and, for a Dataset, every variable checked (``var``, or all
    variables with a ``dayofyear`` dimension).
    """
    if isinstance(threshold, xr.Dataset):
        names = [var] if var is not None else list(threshold.data_vars)
        arrays = [threshold[n] for n in names if "dayofyear" in threshold[n].dims]
    else:
        arrays = [threshold]
    if not arrays:
        return np.array([], dtype=int)

    all_nan: np.ndarray | None = None
    for da in arrays:
        other = [d for d in da.dims if d != "dayofyear"]
        nan_da = da.isnull().all(dim=other) if other else da.isnull()
        nan_doy = np.asarray(nan_da.values, dtype=bool)
        all_nan = nan_doy if all_nan is None else all_nan & nan_doy
    assert all_nan is not None
    return np.asarray(threshold["dayofyear"].values[all_nan]).astype(int)


def threshold_year_gaps(
    threshold: xr.Dataset | xr.DataArray,
    calendar: str,
    var: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Days of a whole year on ``calendar`` for which ``threshold`` has no value.

    Use it on the output of :func:`calday_quantile` to see which days of
    year data cannot be evaluated on. The year has 366 days (leap-year
    layout) for calendars with 29 February, 365 for "noleap" and 360 for
    "360_day", as :func:`calday_quantile` writes them.

    Parameters
    ----------
    threshold : xr.Dataset | xr.DataArray
        Threshold with a ``dayofyear`` dimension.
    calendar : str
        CF calendar of the data the threshold was computed from.
    var : str | None, optional
        Variable to check when ``threshold`` is a Dataset (see
        :func:`threshold_nan_days`).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Sorted days of year that are NaN at every point, and sorted days of
        year absent from the ``dayofyear`` coordinate (e.g. from one season
        of "noleap" or "360_day" data). Both are empty if the threshold
        covers the whole year.

    Raises
    ------
    ValueError
        If ``calendar`` is unknown.
    """
    if calendar not in _THRESHOLD_DAYS_FOR_CALENDAR:
        raise ValueError(
            f"Unknown calendar {calendar!r}; expected one of "
            f"{sorted(_THRESHOLD_DAYS_FOR_CALENDAR)}."
        )
    if "dayofyear" not in threshold.dims:
        return np.array([], dtype=int), np.array([], dtype=int)
    n_year = _THRESHOLD_DAYS_FOR_CALENDAR[calendar][0]
    present = np.asarray(threshold["dayofyear"].values)
    absent = np.setdiff1d(np.arange(1, n_year + 1), present).astype(int)
    return _all_nan_days(threshold, var), absent


def match_threshold_calendar(threshold: _XarrayT, calendar: str) -> _XarrayT:
    """
    Convert a day-of-year threshold to suit data on ``calendar``.

    Threshold files hold no time axis, so their calendar is inferred from the
    length of ``dayofyear``, as written by :func:`calday_quantile`: 366 days
    (leap-year layout, from calendars with 29 February or "all_leap"), 365
    days ("noleap") or 360 days ("360_day"). If that length cannot be looked
    up on ``calendar`` with :func:`threshold_dayofyear`, it is converted:

    - to 366 days for calendars with 29 February ("standard", "julian",
      "all_leap", ...): a 365-day threshold gets 29 February from 28
      February, as in :func:`calday_quantile`.
    - to 365 days for "noleap" from 360 days (366 days is already usable).
    - to 360 days for "360_day": 29 February is dropped from a 366-day
      threshold first.

    Conversions to or from 360 days map days by fraction of the year (see
    ``xarray.Dataset.convert_calendar`` with ``align_on="year"``), so a
    value can move by up to 3 days from its calendar date. Thresholds without
    a ``dayofyear`` dimension are returned unchanged, as are thresholds that
    do not cover a whole year (e.g. computed by :func:`calday_quantile` from
    one season of "noleap" or "360_day" data), whose calendar cannot be
    inferred; a warning is printed for the latter.

    Parameters
    ----------
    threshold : xr.Dataset | xr.DataArray
        Threshold with a ``dayofyear`` dimension numbered 1 to its length.
    calendar : str
        CF calendar of the data the threshold is applied to.

    Returns
    -------
    xr.Dataset | xr.DataArray
        ``threshold``, converted if needed, with ``dayofyear`` numbered from 1.

    Raises
    ------
    ValueError
        If ``calendar`` is unknown, or ``dayofyear`` is not increasing days
        of year within 1-366.
    """
    if "dayofyear" not in threshold.dims:
        return threshold
    if calendar not in _THRESHOLD_DAYS_FOR_CALENDAR:
        raise ValueError(
            f"Unknown calendar {calendar!r}; expected one of "
            f"{sorted(_THRESHOLD_DAYS_FOR_CALENDAR)}."
        )
    n_src = threshold.sizes["dayofyear"]
    doy = threshold["dayofyear"].values
    if n_src not in _THRESHOLD_CALENDAR_BY_DAYS or not np.array_equal(
        doy, np.arange(1, n_src + 1)
    ):
        if (
            n_src > 0
            and np.all(np.diff(doy) > 0)
            and doy[0] >= 1
            and doy[-1] <= max(_THRESHOLD_CALENDAR_BY_DAYS)
        ):
            # A threshold computed from part of the year (e.g. one season of
            # "noleap" or "360_day" data) holds only those days, so its
            # calendar cannot be inferred: use it as it is.
            print(
                f"WARNING: threshold covers only days of year {doy[0]}-{doy[-1]} "
                f"({n_src} days), so its calendar cannot be checked against "
                f"the {calendar!r} calendar of the data; using it unchanged."
            )
            return threshold
        raise ValueError(
            "Threshold dayofyear must be increasing days of year within "
            f"1-{max(_THRESHOLD_CALENDAR_BY_DAYS)}; got {n_src} days "
            f"from {doy[0] if n_src else None} to {doy[-1] if n_src else None}."
        )
    allowed = _THRESHOLD_DAYS_FOR_CALENDAR[calendar]
    if n_src in allowed:
        return threshold

    n_target = allowed[0]
    out = threshold
    if n_src == 366:
        # Drop 29 February (day 60) to get a noleap year
        out = out.drop_sel(dayofyear=_FEB28_DOY + 1)
        out = out.assign_coords(dayofyear=np.arange(1, 366))
    if n_target == 360:
        out = _resample_dayofyear(out, 360)
    else:
        if out.sizes["dayofyear"] == 360:
            out = _resample_dayofyear(out, 365)
        if n_target == 366:
            out = _noleap_to_leap_dayofyear(out)
    print(
        f"Threshold converted from the {_THRESHOLD_CALENDAR_BY_DAYS[n_src]} "
        f"calendar ({n_src} days) to {n_target} days for the {calendar!r} "
        "calendar of the data."
    )
    return out


# SPDX-FileCopyrightText: 2026 CORDEX
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 1.
def ann_extrema(
    x: xr.Dataset,
    var: str,
    maxmin: str = "max",
    season: str | None = None,
    drop_nonfull: bool = True,
    cmean: bool = False,
) -> xr.Dataset:
    """
    Compute the annual maximum or minimum of target variable per year.

    Has options to output annual values or climate mean.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the target variable.
    var : str
        Name of the daily variable.
    maxmin : str, default 'max'
        Type of extreme, options are 'max' or 'min'.
    season : str | None, optional
        Season or Month standard name to filter.
    drop_nonfull : bool, default True
        Treatment of DJF season: True to only include seasons with full 3 months
        of data.
    cmean : bool, default False
        True to compute climate mean over time, False to leave as annual output.

    Returns
    -------
    xr.Dataset
        Annual extrema values of daily variable (or mean thereof).
    """
    x_filtered = filter_by_monthseason(x, season)
    da = x_filtered[[var]]

    if maxmin not in ["max", "min"]:
        print(
            f"WARNING: maxmin='{maxmin}' not in list ['max','min'] so default to 'max'"
        )
        maxmin = "max"

    if season == "DJF":
        annual_extrema = (
            da.resample(time=_FREQ_DJF).max()
            if maxmin == "max"
            else da.resample(time=_FREQ_DJF).min()
        )
        annual_extrema = _drop_nonfull_djf(annual_extrema, da, drop_nonfull)
    else:
        annual_extrema = (
            da.resample(time="1YE").max()
            if maxmin == "max"
            else da.resample(time="1YE").min()
        )

    return annual_extrema.mean(dim="time") if cmean else annual_extrema


def ann_max_nday(
    x: xr.Dataset,
    var: str,
    ndays: int = 5,
    stat: str = "sum",
    season: str | None = None,
    drop_nonfull: bool = True,
    cmean: bool = False,
) -> xr.Dataset:
    """
    Compute the annual maximum of the n-day running total (or mean) per year.

    With the defaults this is the Rx5day index (maximum consecutive 5-day
    precipitation total). Has options to output annual values or climate mean.

    Each n-day window is labelled by its last day and assigned to the year (or
    DJF season) containing that day. Only windows of ``ndays`` consecutive
    calendar days are used: windows spanning a gap in the time axis (e.g. the
    jump between seasons after filtering with ``season``, or missing time
    steps) are discarded, as are windows containing any NaN value.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the target variable.
    var : str
        Name of the daily variable.
    ndays : int, default 5
        Length of the running window in days.
    stat : str, default 'sum'
        Statistic over each window, options are 'sum' (n-day total) or 'mean'
        (n-day mean).
    season : str | None, optional
        Season or Month standard name to filter. Windows must lie entirely
        within the season.
    drop_nonfull : bool, default True
        Treatment of DJF season: True to only include seasons with full 3 months
        of data.
    cmean : bool, default False
        True to compute climate mean over time, False to leave as annual output.

    Returns
    -------
    xr.Dataset
        Annual maximum of the n-day running total or mean of the daily variable
        (or mean thereof).

    Raises
    ------
    ValueError
        If ``ndays`` is less than 1 or ``stat`` is not 'sum' or 'mean'.
    """
    if ndays < 1:
        raise ValueError(f"ndays must be >= 1, got {ndays}")
    if stat not in ["sum", "mean"]:
        raise ValueError(f"stat='{stat}' not in list ['sum', 'mean']")

    x_filtered = filter_by_monthseason(x, season)
    da = x_filtered[[var]]

    # Running n-day statistic, labelled at the last day of each window. The
    # default min_periods (= ndays) gives NaN for any window containing a NaN.
    rolling = da.rolling(time=ndays)
    running = rolling.sum() if stat == "sum" else rolling.mean()

    # Discard windows that are not ndays consecutive calendar days, e.g. those
    # spanning the gap between one season and the next after filtering.
    if ndays > 1:
        tindex = da.indexes["time"]
        span = tindex[ndays - 1 :] - tindex[: -(ndays - 1)]
        contiguous = np.zeros(da.sizes["time"], dtype=bool)
        contiguous[ndays - 1 :] = span == timedelta(days=ndays - 1)
        running = running.where(
            xr.DataArray(contiguous, dims="time", coords={"time": da["time"]})
        )

    if season == "DJF":
        annual_max = _drop_nonfull_djf(
            running.resample(time=_FREQ_DJF).max(), da, drop_nonfull
        )
    else:
        annual_max = running.resample(time="1YE").max()

    return annual_max.mean(dim="time") if cmean else annual_max


def _drop_nonfull_djf(
    resampled: _XarrayT,
    daily_source: xr.Dataset | xr.DataArray,
    drop_nonfull: bool,
) -> _XarrayT:
    """
    Drop incomplete DJF seasons produced by ``1YE-FEB`` resampling.

    Parameters
    ----------
    resampled : xr.Dataset or xr.DataArray
        Seasonally resampled output at frequency ``"1YE-FEB"``.
    daily_source : xr.Dataset or xr.DataArray
        Daily input used to count days per DJF period.
    drop_nonfull : bool
        If True, retain only full DJF seasons (``>= 90`` days); otherwise drop
        trailing single-December segments when period count exceeds unique years.

    Returns
    -------
    xr.Dataset or xr.DataArray
        Filtered DJF resampled output.
    """
    years = np.unique(daily_source[_TIME_YEAR])
    counts = period_day_counts(daily_source, _FREQ_DJF)
    if drop_nonfull:
        return resampled.where(counts >= 90, drop=True)
    if counts.sizes["time"] > len(years):
        return resampled.where(counts >= 59, drop=True)
    return resampled


def _validate_threshold_spatial_shape(
    da: xr.Dataset | xr.DataArray,
    threshold: xr.Dataset | xr.DataArray,
    sdims: tuple[str, str],
) -> None:
    """
    Verify that a threshold field matches the spatial dimensions of ``da``.

    Parameters
    ----------
    da : xr.Dataset or xr.DataArray
        Daily target data.
    threshold : xr.Dataset or xr.DataArray
        Spatial threshold field to validate.
    sdims : tuple[str, str]
        Expected horizontal spatial dimension names.

    Returns
    -------
    None
    """
    if any(da.sizes[d] != threshold.sizes.get(d) for d in sdims):
        raise ValueError(
            f"Spatial shape mismatch: input "
            f"({', '.join(str(da.sizes[d]) for d in sdims)}) "
            f"!= threshold "
            f"({', '.join(str(threshold.sizes.get(d)) for d in sdims)}) "
            f"on dims {sdims}"
        )


def _resolve_event_condition(
    da: xr.Dataset,
    var: str,
    threshold: xr.Dataset | int | float,
    relation: str,
) -> xr.DataArray:
    """
    Broadcast ``threshold`` onto ``da[var]`` and evaluate the boolean event mask.

    Parameters
    ----------
    da : xr.Dataset
        Filtered daily dataset containing ``var``.
    var : str
        Target variable name.
    threshold : xr.Dataset | int | float
        Scalar or spatial/day-of-year threshold.
    relation : str
        Comparison operator name (``'gt'``, ``'ge'``, ``'lt'``, ``'le'``, ``'eq'``, ``'ne'``).

    Returns
    -------
    xr.DataArray
        Boolean event condition aligned with ``da[var]``.
    """
    threshold_new: xr.Dataset | int | float = threshold
    if isinstance(threshold, xr.Dataset):
        sdims = spatial_dims(da, var)
        _validate_threshold_spatial_shape(da, threshold, sdims)
        if set(threshold.dims) - set(sdims):
            threshold_new = threshold.sel(
                dayofyear=threshold_dayofyear(da["time"], threshold)
            )

    if relation not in _RELATION_OPS:
        print(f"WARNING: relation='{relation}' not in list: ")
        print(_RELATION_FALLBACK_MSG)
        relation = "gt"

    return _RELATION_OPS[relation](da[var], threshold_new)


def _valid_event_days(
    da: xr.Dataset, var: str, threshold: xr.Dataset | int | float
) -> xr.Dataset | xr.DataArray:
    """
    Mask of the days on which both the data and the threshold are available.

    Parameters
    ----------
    da : xr.Dataset
        Filtered daily dataset containing ``var``.
    var : str
        Target variable name.
    threshold : xr.Dataset | int | float
        Scalar or spatial/day-of-year threshold.

    Returns
    -------
    xr.Dataset | xr.DataArray
        Boolean mask aligned with ``da[var]``.
    """
    valid = da[var].notnull()
    if not isinstance(threshold, xr.Dataset):
        return valid
    # Reduce to booleans before expanding days of year to the time axis
    has_threshold = threshold.notnull()
    if set(threshold.dims) - set(spatial_dims(da, var)):
        has_threshold = has_threshold.sel(
            dayofyear=threshold_dayofyear(da["time"], threshold)
        )
    return valid & has_threshold


def _finalize_annual_event_output(
    result: xr.Dataset | xr.DataArray,
    var: str,
    cmean: bool,
) -> xr.Dataset:
    """
    Wrap an annual event result in a Dataset and optionally compute its time mean.

    Parameters
    ----------
    result : xr.Dataset | xr.DataArray
        Computed annual event frequency or spell metric.
    var : str
        Variable name to assign when wrapping a DataArray.
    cmean : bool
        If True, average along the ``time`` dimension.

    Returns
    -------
    xr.Dataset
        Final annual or climatological-mean Dataset.
    """
    result_ds = result if isinstance(result, xr.Dataset) else xr.Dataset({var: result})
    return result_ds.mean("time") if cmean else result_ds


def _mask_empty_periods(
    result: _XarrayT, valid: xr.Dataset | xr.DataArray, freq: str
) -> _XarrayT:
    """
    Set periods with no valid days to NaN.

    Comparisons such as ``NaN > threshold`` evaluate to False, so counts and
    spell lengths computed from a boolean event condition come out as 0 for
    masked pixels (e.g. sea in a land-only field), and likewise where the
    threshold is missing. This restores NaN where no day in the period has
    both a value and a threshold, matching ``ann_sum_wrt_array``
    (``sum(min_count=1)``).

    Parameters
    ----------
    result : xr.Dataset or xr.DataArray
        Index resampled at ``freq``.
    valid : xr.Dataset or xr.DataArray
        Daily boolean mask, True where the data and the threshold are available.
    freq : str
        Resampling frequency used to compute ``result``.

    Returns
    -------
    xr.Dataset or xr.DataArray
        ``result`` with NaN where ``valid`` is never True in the period.
    """
    n_valid = valid.resample(time=freq).sum("time")
    return result.where(n_valid > 0)


# SPDX-FileCopyrightText: 2026 CORDEX
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 1.
def ann_freq_wrt_array(
    x: xr.Dataset,
    var: str,
    threshold: xr.Dataset | int | float,
    relation: str = "gt",
    season: str | None = None,
    drop_nonfull: bool = True,
    cmean: bool = False,
) -> xr.Dataset:
    """
    Count number of event days, defined wrt threshold, per year.

    Has options to output annual values or annual mean.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the target variable.
    var : str
        Name of the daily variable.
    threshold : xr.Dataset or int or float
        Array threshold or scalar to define event.
    relation : str, default 'gt'
        Relationship of event to threshold: 'gt', 'ge', 'lt', 'le', 'eq', 'ne'.
    season : str | None, optional
        Season name to filter.
    drop_nonfull : bool, default True
        True to ignore DJF seasons < 90 days.
    cmean : bool, default False
        True to compute climate mean over time, False to leave as annual output.

    Returns
    -------
    xr.Dataset
        Annual count of event days (or mean thereof). NaN where the data or
        the threshold is entirely missing.

    Raises
    ------
    ValueError
        If shape of threshold does not match input or if threshold dimensions are invalid.
    """
    x_filtered = filter_by_monthseason(x, season)
    da = x_filtered[[var]]
    econdition = _resolve_event_condition(da, var, threshold, relation)
    valid = _valid_event_days(da, var, threshold)

    freq = _FREQ_DJF if season == "DJF" else "1YE"
    ann_freq = _mask_empty_periods(
        econdition.resample(time=freq).sum("time"), valid, freq
    )
    if season == "DJF":
        ann_freq = _drop_nonfull_djf(ann_freq, da, drop_nonfull)

    return _finalize_annual_event_output(ann_freq, var, cmean)


# SPDX-FileCopyrightText: 2026 CORDEX
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 1.
def ann_maxspell_wrt_array(
    x: xr.Dataset,
    var: str,
    threshold: xr.Dataset | int | float,
    relation: str = "gt",
    season: str | None = None,
    drop_nonfull: bool = True,
    cmean: bool = False,
) -> xr.Dataset:
    """
    Compute max spell length of event days, defined wrt threshold, per year.

    Has options to output annual values or annual mean.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the target variable.
    var : str
        Name of the daily variable.
    threshold : xr.Dataset or int or float
        Array threshold or scalar to define event.
    relation : str, default 'gt'
        Relationship of event to threshold: 'gt', 'ge', 'lt', 'le', 'eq', 'ne'.
    season : str | None, optional
        Season name to filter.
    drop_nonfull : bool, default True
        Treatment of DJF season: True to only include seasons with full 3 months
        of data.
    cmean : bool, default False
        True to compute climate mean over time, False to leave as annual output.

    Returns
    -------
    xr.Dataset
        Annual max spell length of event days (or mean thereof). NaN where the
        data or the threshold is entirely missing.

    Raises
    ------
    ValueError
        If shape of threshold does not match input or if threshold dimensions are invalid.
    """
    x_filtered = filter_by_monthseason(x, season)
    da = x_filtered[[var]]
    econdition = _resolve_event_condition(da, var, threshold, relation)
    valid = _valid_event_days(da, var, threshold)

    freq = _FREQ_DJF if season == "DJF" else "1YE"
    ann_spell = _mask_empty_periods(ann_max_spell(econdition, freq=freq), valid, freq)
    if season == "DJF":
        ann_spell = _drop_nonfull_djf(ann_spell, da, drop_nonfull)

    return _finalize_annual_event_output(ann_spell, var, cmean)


def ann_spellfreq_wrt_array(
    x: xr.Dataset,
    var: str,
    threshold: xr.Dataset | int | float,
    min_length: int = 6,
    relation: str = "gt",
    season: str | None = None,
    drop_nonfull: bool = True,
    cmean: bool = False,
) -> xr.Dataset:
    """
    Count days in spells of at least ``min_length`` event days per year.

    Event days are defined wrt threshold. Only days belonging to runs of
    >= ``min_length`` consecutive event days are counted (e.g. WSDI/CSDI with
    ``min_length=6``). Spells are split at year (or DJF-season) boundaries.
    Has options to output annual values or annual mean.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the target variable.
    var : str
        Name of the daily variable.
    threshold : xr.Dataset or int or float
        Array threshold or scalar to define event.
    min_length : int, default 6
        Minimum number of consecutive event days for a spell to be counted.
    relation : str, default 'gt'
        Relationship of event to threshold: 'gt', 'ge', 'lt', 'le', 'eq', 'ne'.
    season : str | None, optional
        Season name to filter.
    drop_nonfull : bool, default True
        True to ignore DJF seasons < 90 days.
    cmean : bool, default False
        True to compute climate mean over time, False to leave as annual output.

    Returns
    -------
    xr.Dataset
        Annual count of days in spells of length >= ``min_length``
        (or mean thereof). NaN where the data or the threshold is entirely
        missing.

    Raises
    ------
    ValueError
        If ``min_length`` < 1 or if shape of threshold does not match input.
    """
    if min_length < 1:
        raise ValueError(f"min_length must be >= 1, got {min_length}")

    x_filtered = filter_by_monthseason(x, season)
    da = x_filtered[[var]]
    econdition = _resolve_event_condition(da, var, threshold, relation)
    valid = _valid_event_days(da, var, threshold)

    freq = _FREQ_DJF if season == "DJF" else "1YE"
    ann_sfreq = _mask_empty_periods(
        ann_spell_days(econdition, min_length, freq=freq), valid, freq
    )
    if season == "DJF":
        ann_sfreq = _drop_nonfull_djf(ann_sfreq, da, drop_nonfull)

    return _finalize_annual_event_output(ann_sfreq, var, cmean)


# SPDX-FileCopyrightText: 2026 CORDEX
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 1.
def ann_sdii(
    x: xr.Dataset,
    var: str,
    season: str | None = None,
    wet_threshold: float = 1.0,
    drop_nonfull: bool = True,
    cmean: bool = False,
) -> xr.Dataset:
    """
    Compute the simple precipitation intensity index (average rainfall on wet days).

    Has options to output annual values or annual mean.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the precipitation variable.
    var : str
        Variable name of daily precipitation.
    season : str | None, optional
        Season name to filter before computing the index.
    wet_threshold : float, default 1.0
        Minimum precipitation to consider a wet day.
    drop_nonfull : bool, default True
        Treatment of DJF season: True to only include seasons with full 3 months
        of data.
    cmean : bool, default False
        True to compute climate mean over time, False to leave as annual output.

    Returns
    -------
    xr.Dataset
        Simple precipitation intensity index.
    """
    x_filtered = filter_by_monthseason(x, season)
    da = x_filtered[[var]]
    wet = da.where(da >= wet_threshold)

    if season == "DJF":
        output = _drop_nonfull_djf(
            wet.resample(time=_FREQ_DJF).mean(dim="time"), da, drop_nonfull
        )
    else:
        output = wet.resample(time="1YE").mean(dim="time")

    if cmean:
        output = output.mean("time")

    return output


def _resolve_sum_threshold(
    x_filtered: xr.Dataset,
    da: xr.DataArray,
    var: str,
    threshold: xr.Dataset | xr.DataArray | int | float,
) -> xr.DataArray | int | float:
    """
    Resolve a scalar, DataArray, or Dataset threshold for ``ann_sum_wrt_array``.

    Parameters
    ----------
    x_filtered : xr.Dataset
        Season-filtered dataset containing ``var``.
    da : xr.DataArray
        Target daily DataArray.
    var : str
        Variable name.
    threshold : xr.Dataset | xr.DataArray | int | float
        Scalar or spatial/day-of-year threshold.

    Returns
    -------
    xr.DataArray | int | float
        Broadcast-ready threshold aligned with ``da``.
    """
    if isinstance(threshold, (int, float)):
        return threshold
    if isinstance(threshold, xr.Dataset):
        if var in threshold.data_vars:
            thresh_da: xr.DataArray = threshold[var]
        elif len(threshold.data_vars) == 1:
            thresh_da = threshold[next(iter(threshold.data_vars))]
        else:
            raise ValueError(
                f"Threshold Dataset has no variable '{var}' and more than one "
                f"data variable: {list(threshold.data_vars)}"
            )
    else:
        thresh_da = threshold

    sdims = spatial_dims(x_filtered, var)
    _validate_threshold_spatial_shape(da, thresh_da, sdims)
    if "dayofyear" in thresh_da.dims:
        return thresh_da.sel(dayofyear=threshold_dayofyear(da["time"], thresh_da))
    return thresh_da


def ann_sum_wrt_array(
    x: xr.Dataset,
    var: str,
    threshold: xr.Dataset | xr.DataArray | int | float,
    season: str | None = None,
    drop_nonfull: bool = True,
    cmean: bool = False,
) -> xr.Dataset:
    """
    Compute the total precipitation from days exceeding a threshold, per year.

    E.g. R95pTOT-style totals when ``threshold`` is a 95th percentile field, or
    PRCPTOT-style wet-day totals when ``threshold`` is a scalar such as 1.0.
    Has options to output annual values or annual mean.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the precipitation variable.
    var : str
        Variable name of daily precipitation.
    threshold : xr.Dataset or xr.DataArray or int or float
        Scalar threshold, or threshold field. A field must match the spatial
        shape of ``x``; it may optionally carry a ``dayofyear`` dimension (e.g.
        output of ``calday_quantile``), which is mapped onto the time axis. If a
        Dataset, ``threshold[var]`` is used (or its only variable).
    season : str | None, optional
        Season name to filter before computing the index.
    drop_nonfull : bool, default True
        Treatment of DJF season: True to only include seasons with full 3 months
        of data.
    cmean : bool, default False
        True to compute climate mean over time, False to leave as annual output.

    Returns
    -------
    xr.Dataset
        Annual total of precipitation on days with values > threshold (or mean
        thereof). Years with no exceedances give 0; points where the data or
        the threshold is entirely missing are NaN.

    Raises
    ------
    ValueError
        If threshold spatial shape does not match input, or a threshold Dataset
        has no unambiguous variable to use.
    """
    x_filtered = filter_by_monthseason(x, season)
    da = x_filtered[var]
    threshold_new = _resolve_sum_threshold(x_filtered, da, var, threshold)

    # Keep values above threshold, 0 elsewhere, NaN where input or threshold
    # is missing
    valid = da.notnull()
    if isinstance(threshold_new, xr.DataArray):
        valid = valid & threshold_new.notnull()
    exceed = xr.where(da > threshold_new, da, 0.0).where(valid)
    # Drop dayofyear coord picked up from a day-of-year threshold
    exceed = exceed.drop_vars("dayofyear", errors="ignore")

    if season == "DJF":
        output = _drop_nonfull_djf(
            exceed.resample(time=_FREQ_DJF).sum(dim="time", min_count=1),
            da,
            drop_nonfull,
        )
    else:
        output = exceed.resample(time="1YE").sum(dim="time", min_count=1)

    if cmean:
        output = output.mean("time")

    return output.to_dataset(name=var)


# SPDX-FileCopyrightText: 2026 CORDEX
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 1.
def interannual_var(
    x: xr.Dataset,
    var: str,
    season: str | None = None,
    drop_nonfull: bool = True,
) -> xr.Dataset:
    """
    Compute the interannual variability of the target variable along time.

    Filters dataset and handles seasons including DJF.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the target variable.
    var : str
        Variable name to analyse.
    season : str | None, optional
        Season name to filter before computing the index.
    drop_nonfull : bool, default True
        Treatment of DJF season: True to only include seasons with full 3 months
        of data.

    Returns
    -------
    xr.Dataset
        Interannual variability computed along the time dimension.
    """
    x_filtered = filter_by_monthseason(x, season)
    da = x_filtered[[var]]

    if season == "DJF":
        output = _drop_nonfull_djf(
            da.resample(time=_FREQ_DJF).mean(dim="time"), da, drop_nonfull
        )
        output_std: xr.Dataset = output.std("time")
    else:
        output_std = da.resample(time="1YE").mean(dim="time").std("time")

    return output_std


# SPDX-FileCopyrightText: 2026 CORDEX
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 1.
def lag1_corr(x: xr.Dataset, var: str, season: str | None = None) -> xr.Dataset:
    """
    Compute the lag-1 autocorrelation of the target variable along time.

    Filters dataset, then only pairs values exactly one day apart, so that
    jumps between seasons/months after filtering and missing time steps never
    contribute a pair with more than a day lag. Expects daily data.

    Parameters
    ----------
    x : xr.Dataset
        Dataset containing the target variable.
    var : str
        Variable name to analyse.
    season : str | None, optional
        Season name to filter before computing the index.

    Returns
    -------
    xr.Dataset
        Lag-1 autocorrelation computed along the time dimension.
    """
    x_filtered = filter_by_monthseason(x, season)
    da = x_filtered[var]
    shifted = da.shift(time=1)

    # Keep only pairs whose time steps are exactly one day apart. This masks
    # the boundaries between seasons/months left by filtering (whatever month
    # the data starts in) and any gaps in the time axis. Works for both
    # numpy datetimes and cftime calendars. NaN values are handled by xr.corr,
    # which only uses time steps where both arrays are valid.
    tindex = da.indexes["time"]
    contiguous = np.zeros(da.sizes["time"], dtype=bool)
    contiguous[1:] = (tindex[1:] - tindex[:-1]) == timedelta(days=1)
    shifted = shifted.where(
        xr.DataArray(contiguous, dims="time", coords={"time": da["time"]})
    )

    lag1_corr_da = xr.corr(da, shifted, dim="time")
    return xr.Dataset({var: lag1_corr_da})
