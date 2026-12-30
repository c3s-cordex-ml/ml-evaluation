# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

"""Tests of the spell-length helpers against a simple per-series reference."""

from __future__ import annotations

from itertools import groupby

import numpy as np
import pytest
import xarray as xr

from ml_evaluation.evaluation.utils import (
    ann_max_spell,
    ann_spell_days,
    max_spell_length,
    spell_days_length,
)


def _runs(series: np.ndarray) -> list[int]:
    """Lengths of the runs of True in a 1D boolean series."""
    return [len(list(group)) for flag, group in groupby(series.tolist()) if flag]


def _ref_max(series: np.ndarray) -> float:
    return float(max(_runs(series), default=0))


def _ref_days(series: np.ndarray, min_length: int) -> float:
    return float(sum(n for n in _runs(series) if n >= min_length))


@pytest.mark.parametrize("probability", [0.0, 0.3, 0.8, 1.0])
@pytest.mark.parametrize("n_time", [0, 1, 6, 90, 366])
def test_spell_lengths_match_reference(n_time: int, probability: float) -> None:
    """Multi-dimensional input gives the reference result for every series."""
    condition = np.random.default_rng(0).random((2, 5, n_time)) < probability

    result = max_spell_length(condition)
    assert result.dtype == float
    expected = [[_ref_max(s) for s in row] for row in condition]
    np.testing.assert_array_equal(result, expected)

    for min_length in (1, 2, 6, 400):
        days = spell_days_length(condition, min_length)
        assert days.dtype == float
        expected = [[_ref_days(s, min_length) for s in row] for row in condition]
        np.testing.assert_array_equal(days, expected)


def test_spell_lengths_accept_one_series() -> None:
    """A 1D series, with spells of 2 and 3 days, gives a scalar."""
    condition = np.array([True, True, False, True, True, True])
    assert max_spell_length(condition) == 3.0
    assert spell_days_length(condition, 3) == 3.0
    assert spell_days_length(condition, 2) == 5.0


def _condition() -> xr.DataArray:
    """Three years of daily events, with a spell across the first new year."""
    time = xr.date_range("2001-01-01", "2003-12-31", freq="D")
    data = np.random.default_rng(1).random((time.size, 2, 3, 4)) < 0.7
    data[355:375] = True
    return xr.DataArray(
        data, dims=("time", "member", "lat", "lon"), coords={"time": time}
    )


def test_annual_spells_split_at_year_boundaries() -> None:
    """Each year is handled on its own, as in the per-series reference."""
    condition = _condition()
    max_spell = ann_max_spell(condition).transpose("time", ...)
    spell_days = ann_spell_days(condition, 6).transpose("time", ...)
    assert max_spell.sizes == {"time": 3, "member": 2, "lat": 3, "lon": 4}

    for i, year in enumerate((2001, 2002, 2003)):
        values = condition.sel(time=str(year)).values
        np.testing.assert_array_equal(
            max_spell[i], np.apply_along_axis(_ref_max, 0, values)
        )
        np.testing.assert_array_equal(
            spell_days[i], np.apply_along_axis(_ref_days, 0, values, 6)
        )


def test_annual_spells_dask_matches_numpy() -> None:
    """Dask input stays lazy, NumPy input stays NumPy, and results agree."""
    condition = _condition()
    chunked = condition.chunk({"time": 50, "lat": 2})
    for lazy, eager in (
        (ann_max_spell(chunked), ann_max_spell(condition)),
        (ann_spell_days(chunked, 6), ann_spell_days(condition, 6)),
    ):
        assert lazy.chunks is not None
        assert eager.chunks is None
        xr.testing.assert_identical(lazy.compute(), eager)
