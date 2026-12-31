# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

# NOTE: This module contains third-party code distributed under the MIT License.
# Each third-party function is marked with an SPDX header immediately above its
# definition. Full copyright notices and license texts are in
# THIRD_PARTY_NOTICES.md (the project's own license is in LICENSE).

from __future__ import annotations

import numbers
import warnings

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any, Callable, Literal, NamedTuple, cast, overload

import numpy as np
import scipy as sp
import xarray as xr
from numpy import fft
from scipy.stats import (
    wasserstein_distance as scipy_wasserstein_distance,
)
from scipy.spatial.distance import jensenshannon

from ml_evaluation.evaluation.utils import (
    filter_by_monthseason,
    xr_spearman_corr,
)
from ml_evaluation.evaluation.indices import threshold_dayofyear
from ml_evaluation.transformations import spatial_dims

# Reference index values with a magnitude below this are treated as zero when
# dividing by them (relative bias, ratio): the result is NaN, not inf. The same
# applies to the ensemble-mean RMSE in the spread-skill ratio. Kept tiny
# because indices are in physical units, which may be small for some variables.
_DIV_EPS = 1e-12
_ERR_EXTRA_DIMS = "Error: can't handle x1 with more than one extra dim than x0"
_ERR_UNEXPECTED_KWARGS = "Unexpected keyword argument(s): "


def _raise_unexpected_kwargs(kwargs: dict[str, Any]) -> None:
    """
    Raise a ``TypeError`` if ``kwargs`` contains any unconsumed keyword arguments.

    Parameters
    ----------
    kwargs : dict[str, Any]
        Remaining keyword argument mapping after popping supported legacy aliases.

    Returns
    -------
    None
    """
    if kwargs:
        raise TypeError(f"{_ERR_UNEXPECTED_KWARGS}{sorted(kwargs)}")


# SPDX-FileCopyrightText: 2026 CORDEX
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 1.
@overload
def bias_index(
    x0: xr.Dataset,
    x1: xr.Dataset,
    index_fn: Callable[..., xr.Dataset | xr.DataArray],
    season: str | None = None,
    relative: bool = False,
    output_index: Literal[False] = False,
    *,
    x0_index_kwargs: dict[str, Any] | None = None,
    x1_index_kwargs: dict[str, Any] | None = None,
    **index_kwargs: Any,
) -> xr.Dataset | xr.DataArray: ...


@overload
def bias_index(
    x0: xr.Dataset,
    x1: xr.Dataset,
    index_fn: Callable[..., xr.Dataset | xr.DataArray],
    season: str | None = None,
    relative: bool = False,
    output_index: Literal[True] = ...,
    *,
    x0_index_kwargs: dict[str, Any] | None = None,
    x1_index_kwargs: dict[str, Any] | None = None,
    **index_kwargs: Any,
) -> tuple[
    xr.Dataset | xr.DataArray, xr.Dataset | xr.DataArray, xr.Dataset | xr.DataArray
]: ...


@overload
def bias_index(
    x0: xr.Dataset,
    x1: xr.Dataset,
    index_fn: Callable[..., xr.Dataset | xr.DataArray],
    season: str | None = None,
    relative: bool = False,
    output_index: bool = False,
    *,
    x0_index_kwargs: dict[str, Any] | None = None,
    x1_index_kwargs: dict[str, Any] | None = None,
    **index_kwargs: Any,
) -> (
    xr.Dataset
    | xr.DataArray
    | tuple[
        xr.Dataset | xr.DataArray, xr.Dataset | xr.DataArray, xr.Dataset | xr.DataArray
    ]
): ...


def bias_index(
    x0: xr.Dataset,
    x1: xr.Dataset,
    index_fn: Callable[..., xr.Dataset | xr.DataArray],
    season: str | None = None,
    relative: bool = False,
    output_index: bool = False,
    *,
    x0_index_kwargs: dict[str, Any] | None = None,
    x1_index_kwargs: dict[str, Any] | None = None,
    **index_kwargs: Any,
) -> (
    xr.Dataset
    | xr.DataArray
    | tuple[
        xr.Dataset | xr.DataArray, xr.Dataset | xr.DataArray, xr.Dataset | xr.DataArray
    ]
):
    """
    Compute the bias between x0 and x1 for a supplied index function.

    Filters datasets using the season filter before computing index values.

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset.
    index_fn : Callable[..., xr.Dataset | xr.DataArray]
        Function computing the desired index.
    season : str | None, optional
        Season to filter before computing the index.
    relative : bool, default False
        If True, return the relative bias. It is NaN wherever
        ``|x0 index| < 1e-12``, since it is undefined there.
    output_index : bool, default False
        If True, output indices too: bias, x0_index, x1_index
    x0_index_kwargs : Any
        Additional keyword arguments specific to x0,
        passed to the index function,
        e.g. x0_index_kwargs={"threshold": targ_thresh}
    x1_index_kwargs : Any
        Additional keyword arguments specific to x1,
        passed to the index function,
        e.g. x1_index_kwargs={"threshold": pred_thresh}
    **index_kwargs : Any
        Additional keyword arguments passed to the index function.

    Returns
    -------
    xr.Dataset or xr.DataArray or tuple
        The return type depends on ``output_index``:

        - ``output_index=False`` (default): the absolute (x1 - x0) or relative
          ((x1 - x0) / x0) bias of the selected index, as an xr.Dataset or
          xr.DataArray (the same type ``index_fn`` returns).
        - ``output_index=True``: a 3-tuple ``(bias, x0_index, x1_index)``,
          where ``bias`` is as above and ``x0_index`` / ``x1_index`` are the
          index values computed for x0 and x1, each an xr.Dataset or
          xr.DataArray.
    """

    shared_kwargs = dict(index_kwargs)
    if season is not None:
        shared_kwargs.setdefault("season", season)

    x0_kwargs = {**shared_kwargs, **(x0_index_kwargs or {})}
    x1_kwargs = {**shared_kwargs, **(x1_index_kwargs or {})}

    x0_index = index_fn(x0, **x0_kwargs)
    x1_index = index_fn(x1, **x1_kwargs)

    bias = x1_index - x0_index

    if relative:
        # Mask where the reference index is ~0 (e.g. a dry pixel): undefined
        bias = (bias / x0_index).where(np.abs(x0_index) >= _DIV_EPS)

    if output_index:
        return bias, x0_index, x1_index

    else:
        return bias


# SPDX-FileCopyrightText: 2026 CORDEX
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 1.
@overload
def ratio_index(
    x0: xr.Dataset,
    x1: xr.Dataset,
    index_fn: Callable[..., xr.Dataset | xr.DataArray],
    season: str | None = None,
    output_index: Literal[False] = False,
    *,
    x0_index_kwargs: dict[str, Any] | None = None,
    x1_index_kwargs: dict[str, Any] | None = None,
    **index_kwargs: Any,
) -> xr.Dataset | xr.DataArray: ...


@overload
def ratio_index(
    x0: xr.Dataset,
    x1: xr.Dataset,
    index_fn: Callable[..., xr.Dataset | xr.DataArray],
    season: str | None = None,
    output_index: Literal[True] = ...,
    *,
    x0_index_kwargs: dict[str, Any] | None = None,
    x1_index_kwargs: dict[str, Any] | None = None,
    **index_kwargs: Any,
) -> tuple[
    xr.Dataset | xr.DataArray, xr.Dataset | xr.DataArray, xr.Dataset | xr.DataArray
]: ...


@overload
def ratio_index(
    x0: xr.Dataset,
    x1: xr.Dataset,
    index_fn: Callable[..., xr.Dataset | xr.DataArray],
    season: str | None = None,
    output_index: bool = False,
    *,
    x0_index_kwargs: dict[str, Any] | None = None,
    x1_index_kwargs: dict[str, Any] | None = None,
    **index_kwargs: Any,
) -> (
    xr.Dataset
    | xr.DataArray
    | tuple[
        xr.Dataset | xr.DataArray, xr.Dataset | xr.DataArray, xr.Dataset | xr.DataArray
    ]
): ...


def ratio_index(
    x0: xr.Dataset,
    x1: xr.Dataset,
    index_fn: Callable[..., xr.Dataset | xr.DataArray],
    season: str | None = None,
    output_index: bool = False,
    *,
    x0_index_kwargs: dict[str, Any] | None = None,
    x1_index_kwargs: dict[str, Any] | None = None,
    **index_kwargs: Any,
) -> (
    xr.Dataset
    | xr.DataArray
    | tuple[
        xr.Dataset | xr.DataArray, xr.Dataset | xr.DataArray, xr.Dataset | xr.DataArray
    ]
):
    """
    Compute the ratio between x1 and x0 for a supplied index function.

    Filters datasets using the season filter before computing index values.

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset.
    index_fn : Callable[..., xr.Dataset | xr.DataArray]
        Function computing the desired index.
    season : str | None, optional
        Season to filter before computing the index.
    output_index : bool, default False
        If True, output indices too: ratio, x0_index, x1_index
    x0_index_kwargs : Any
        Additional keyword arguments specific to x0,
        passed to the index function.
    x1_index_kwargs : Any
        Additional keyword arguments specific to x1,
        passed to the index function.
    **index_kwargs : Any
        Additional keyword arguments passed to the index function.

    Returns
    -------
    xr.Dataset or xr.DataArray or tuple
        The return type depends on ``output_index``:

        - ``output_index=False`` (default): the ratio x1 / x0 of the selected
          index, as an xr.Dataset or xr.DataArray (the same type ``index_fn``
          returns). NaN wherever ``|x0 index| < 1e-12`` (undefined).
        - ``output_index=True``: a 3-tuple ``(ratio, x0_index, x1_index)``,
          where ``ratio`` is as above and ``x0_index`` / ``x1_index`` are the
          index values computed for x0 and x1, each an xr.Dataset or
          xr.DataArray.
    """

    shared_kwargs = dict(index_kwargs)
    if season is not None:
        shared_kwargs.setdefault("season", season)

    x0_kwargs = {**shared_kwargs, **(x0_index_kwargs or {})}
    x1_kwargs = {**shared_kwargs, **(x1_index_kwargs or {})}

    x0_index = index_fn(x0, **x0_kwargs)
    x1_index = index_fn(x1, **x1_kwargs)

    # Mask where the reference index is ~0 (e.g. a dry pixel): undefined
    ratio = (x1_index / x0_index).where(np.abs(x0_index) >= _DIV_EPS)

    if output_index:
        return ratio, x0_index, x1_index

    else:
        return ratio


def rmse_index(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var: str,
    dim: str | tuple[str, ...] | None = None,
    index_fn: Callable[..., xr.Dataset | xr.DataArray] | None = None,
    season: str | None = None,
    mae: bool = False,
    mse: bool = False,
    **index_kwargs: Any,
) -> xr.Dataset | xr.DataArray:
    """
    Compute the RMSE between x0 and x1 for a supplied index function.

    Provides options for alternative error types like MAE or MSE.

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset.
    var : str
        Variable name to analyse.
    dim : str or tuple of str or None, optional
        Dimension(s) along which to compute the RMSE.
    index_fn : Callable[..., xr.Dataset | xr.DataArray] or None, optional
        Function computing the desired index (None for raw data).
    season : str | None, optional
        Season to filter before computing the index.
    mae : bool, default False
        If True, return the mean absolute error.
    mse : bool, default False
        If True, return the mean squared error.
    **index_kwargs : Any
        Additional keyword arguments passed to the index function.

    Returns
    -------
    xr.Dataset or xr.DataArray
        RMSE, MAE, or MSE for the selected index.

    Raises
    ------
    ValueError
        If mae and mse can't both be True.
    """
    if mae and mse:
        raise ValueError("Error: mae and mse can't both be True")
    rmse_flag = not (mae or mse)

    if index_fn is None:
        x0_index: xr.Dataset | xr.DataArray = filter_by_monthseason(x0, season)[[var]]
        x1_index: xr.Dataset | xr.DataArray = filter_by_monthseason(x1, season)[[var]]
    else:
        call_kwargs = dict(index_kwargs)
        if season is not None:
            call_kwargs.setdefault("season", season)
        if var is not None:
            call_kwargs.setdefault("var", var)
        x0_index = index_fn(x0, **call_kwargs)
        x1_index = index_fn(x1, **call_kwargs)

    diff = x1_index - x0_index
    metric_field = abs(diff) if mae else diff**2
    # Without Dask, xarray averages over all dims with bottleneck, whose float32
    # running total drifts by several percent on large arrays. Accumulate in
    # float64 there; the data stay float32 to save memory. Partial averages
    # (fields, series) are accurate as they are.
    all_dims = set(metric_field.dims)
    if dim is None:
        reduced = all_dims
    else:
        reduced = {dim} if isinstance(dim, str) else set(dim)
    mean_kwargs: dict[str, Any] = {"dtype": "float64"} if reduced == all_dims else {}
    error_result: xr.Dataset | xr.DataArray = metric_field.mean(dim=dim, **mean_kwargs)
    if rmse_flag:
        error_result = np.sqrt(error_result)  # type: ignore[assignment]

    return error_result


def corr_index(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var: str,
    dim: str | tuple[str, ...] | None = None,
    index_fn: Callable[..., xr.Dataset | xr.DataArray] | None = None,
    season: str | None = None,
    srank: bool = False,
    **index_kwargs: Any,
) -> xr.Dataset | xr.DataArray:
    """
    Compute the Correlation between x0 and x1 for a supplied index function.

    Default is Pearson's correlation, with option for Spearman's rank correlation.

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset.
    var : str
        Variable name to analyse.
    dim : str or tuple of str or None, optional
        Dimension(s) along which to compute the correlation.
    index_fn : Callable[..., xr.Dataset | xr.DataArray] or None, optional
        Function computing the desired index (None for raw data).
    season : str | None, optional
        Season to filter before computing the index.
    srank : bool, default False
        If True, return the Spearman's rank correlation instead.
    **index_kwargs : Any
        Additional keyword arguments passed to the index function.

    Returns
    -------
    xr.Dataset or xr.DataArray
        Correlation result for the selected index.
    """
    pcorr = True
    if srank:
        pcorr = False

    x0_index: xr.Dataset | xr.DataArray
    x1_index: xr.Dataset | xr.DataArray

    if index_fn is None:
        x0_index = filter_by_monthseason(x0, season)[[var]]
        x1_index = filter_by_monthseason(x1, season)[[var]]
    else:
        call_kwargs = dict(index_kwargs)
        if season is not None and "season" not in call_kwargs:
            call_kwargs["season"] = season
        if var is not None and "var" not in call_kwargs:
            call_kwargs["var"] = var

        x0_index = index_fn(x0, **call_kwargs)
        x1_index = index_fn(x1, **call_kwargs)

    corr_result = x0_index.mean(dim=dim) * 0.0

    # xr.corr requires DataArray
    if pcorr:
        corr_result = corr_result + xr.corr(x1_index[var], x0_index[var], dim=dim)
    elif srank:
        corr_result = corr_result + xr_spearman_corr(
            x1_index[var], x0_index[var], dim=dim
        )

    return corr_result


# SPDX-FileCopyrightText: 2026 CORDEX
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 1.
def bias_multivariable_correlation(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var_x: str,
    var_y: str,
    season: str | None = None,
    srank: bool = False,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    """
    Compute correlations between two variables for x0 and x1 datasets.

    Default is Pearson's correlation, with option for Spearman's rank correlation.

    Returns the correlations and bias between the reference and predicted datasets.

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset containing ``var_x`` and ``var_y``.
    x1 : xr.Dataset
        Predicted dataset containing ``var_x`` and ``var_y``.
    var_x : str
        Name of the first variable used in the correlation computation.
    var_y : str
        Name of the second variable used in the correlation computation.
    season : str | None, optional
        Season to filter before computing the correlations.
    srank : bool, default False
        If True, return the Spearman's rank correlation instead.

    Returns
    -------
    tuple of xr.Dataset
        Datasets of the x0 correlation, x1 correlation and correlation bias
        (x1 - x0), each holding a single variable named ``f"{var_x}_{var_y}"``.

    Raises
    ------
    ValueError
        If no matches found for dimensions.
    """
    pcorr = True
    if srank:
        pcorr = False

    x0_filtered = filter_by_monthseason(x0, season)
    x1_filtered = filter_by_monthseason(x1, season)

    dim = ("time",)

    dim_list = list(x0_filtered.dims)
    matches = [dim1 for dim1 in dim_list if dim1 in dim]
    if not matches:
        raise ValueError(f"Error: no matches found for {list(dim)} in {dim_list}")

    x0_corr_xarray = x0_filtered[var_x].mean(dim=dim) * 0.0
    x1_corr_xarray = x1_filtered[var_x].mean(dim=dim) * 0.0

    # xr.corr requires DataArray
    if pcorr:
        x0_corr_xarray = x0_corr_xarray + xr.corr(
            x0_filtered[var_x], x0_filtered[var_y], dim=dim
        )
        x1_corr_xarray = x1_corr_xarray + xr.corr(
            x1_filtered[var_x], x1_filtered[var_y], dim=dim
        )
    elif srank:
        x0_corr_xarray = x0_corr_xarray + xr_spearman_corr(
            x0_filtered[var_x], x0_filtered[var_y], dim=dim
        )
        x1_corr_xarray = x1_corr_xarray + xr_spearman_corr(
            x1_filtered[var_x], x1_filtered[var_y], dim=dim
        )

    correlation_bias = x1_corr_xarray - x0_corr_xarray

    name = f"{var_x}_{var_y}"
    output_ds = (
        x0_corr_xarray.to_dataset(name=name),
        x1_corr_xarray.to_dataset(name=name),
        correlation_bias.to_dataset(name=name),
    )

    return output_ds


_PSD_FILL_OPTIONS = ("mean", "zero", "raise")


def _psd_fields(
    arr: np.ndarray, r: np.ndarray, nr: np.ndarray, nbins: int, fill: str = "mean"
) -> np.ndarray:
    """
    Radially averaged PSD of every 2D field in ``arr`` (shape ``(..., ny, nx)``).

    NaN are filled before the FFT with the field's own mean (``fill="mean"``),
    which only alters the k=0 bin, or with 0.0 (``fill="zero"``), which is only
    sensible where 0 is the natural background (e.g. precipitation): for a
    variable like temperature in K it creates ~290 K cliffs at the mask edge
    that swamp the high-wavenumber power.
    """
    ny, nx = arr.shape[-2:]
    flat = arr.reshape(-1, ny, nx)
    out = np.empty((flat.shape[0], nbins), dtype=np.float64)
    for i, field in enumerate(flat):
        nan = np.isnan(field)
        if nan.any():
            if fill == "raise":
                raise ValueError("NaN in field passed to psd with fill='raise'")
            fill_value = np.nanmean(field) if fill == "mean" else 0.0
            field = np.where(nan, fill_value, field)
        spec = fft.fftshift(fft.fft2(field))
        power = np.abs(spec) ** 2 / (ny * nx)  # standardise by grid size
        out[i] = (np.bincount(r, power.ravel(), minlength=len(nr)) / nr)[:nbins]
    return out.reshape(*arr.shape[:-2], nbins)


_PSD_METHODS = ("cordex", "wavenumber")
_EARTH_RADIUS_KM = 6371.0
# Horizontal dim pairs whose 1-D coords are (rotated) latitude/longitude in degrees
_PSD_LATLON_DIMS = (("lat", "lon"), ("latitude", "longitude"), ("rlat", "rlon"))
_M_UNITS = {"m", "metre", "meter", "metres", "meters"}
_KM_UNITS = {"km", "kilometre", "kilometer", "kilometres", "kilometers"}


class _PsdBins(NamedTuple):
    """Radial binning of a (fftshift-ed) 2D spectrum."""

    r: np.ndarray  # bin index of every pixel, flattened
    nr: np.ndarray  # pixels per bin (>= 1)
    nbins: int  # bins kept
    wavenumber: np.ndarray | None  # bin wavenumbers (None for "cordex")
    units: str | None  # unit of length the wavenumbers are per


def _cordex_bins(ny: int, nx: int, cutoff: bool) -> _PsdBins:
    """Original CORDEX binning: integer pixel distance from the array centre."""
    # Same radial binning as utils.radial_average, computed once
    y, x = np.indices((ny, nx))
    center = np.array([(x.max() - x.min()) / 2.0, (y.max() - y.min()) / 2.0])
    r = np.hypot(x - center[0], y - center[1]).astype(np.int32).ravel()
    nr = np.maximum(np.bincount(r), 1)
    nbins = len(nr)
    if cutoff:
        # Option to ignore wavelengths that aren't fully resolved
        max_ll = min(ny, nx)
        nmax = max_ll // 2 + 1 if max_ll % 2 == 1 else max_ll // 2
        nbins = min(nbins, nmax)
    return _PsdBins(r, nr, nbins, None, None)


def _wavenumber_bins(
    ny: int, nx: int, dy: float, dx: float, cutoff: bool, units: str
) -> _PsdBins:
    """
    Binning by true wavenumber ``|k| = hypot(ky, kx)``, from ``fftfreq``.

    The bin width is the fundamental of the shorter side of the domain,
    ``dk = 1 / min(ny * dy, nx * dx)``, so every bin has samples along both
    axes. With ``cutoff`` the bins stop at the lower of the two Nyquist
    wavenumbers, ``min(1 / (2 dy), 1 / (2 dx))``: for equal spacing that is
    ``min(ny, nx) // 2 + 1`` bins.
    """
    ky = fft.fftfreq(ny, d=dy)
    kx = fft.fftfreq(nx, d=dx)
    dk = max(1.0 / (ny * dy), 1.0 / (nx * dx))
    k = np.hypot(ky[:, None], kx[None, :])
    # fftshift so the bin indices line up with the fftshift-ed spectrum
    r = fft.fftshift(np.rint(k / dk).astype(np.int64)).ravel()
    nr = np.maximum(np.bincount(r), 1)
    nbins = len(nr)
    if cutoff:
        k_nyquist = min(1.0 / (2.0 * dy), 1.0 / (2.0 * dx))
        nbins = min(nbins, int(np.floor(k_nyquist / dk + 1e-9)) + 1)
    return _PsdBins(r, nr, nbins, np.arange(nbins) * dk, units)


def _regular_spacing(coord: np.ndarray, name: str) -> float:
    """Median absolute step of a 1-D coord; warns if it is not regular."""
    steps = np.abs(np.diff(coord))
    step = float(np.median(steps))
    if not step > 0:  # also catches a NaN step
        raise ValueError(f"Coordinate {name!r} has zero spacing")
    if np.max(np.abs(steps - step)) > 0.01 * step:
        warnings.warn(
            f"Coordinate {name!r} is not regularly spaced; psd uses its median "
            f"step ({step:g}).",
            stacklevel=4,
        )
    return step


def _haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Great-circle distance in km between points given in radians."""
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _grid_spacing(da: xr.DataArray, ydim: str, xdim: str) -> tuple[float, float, str]:
    """
    Physical grid spacing ``(dy, dx, units)`` of ``da``'s horizontal grid.

    In order of preference:

    1. 1-D (rotated) lat/lon coords in degrees: ``dy = R dlat`` and
       ``dx = R dlon cos(lat)``. The true x spacing shrinks with latitude, but
       a 2D FFT needs a single one, so the domain mean of ``cos(lat)`` is used
       and a warning is raised if ``cos(lat)`` varies by more than 10 % over
       the domain (e.g. a regular lat/lon grid spanning 35-70N). Rotated-pole
       grids centred on the rotated equator are barely affected.
    2. 1-D projected y/x coords with ``units`` of m or km.
    3. 2-D auxiliary lat/lon coords over (y, x): mean great-circle distance
       between neighbouring grid points along each axis.
    4. Otherwise square cells of one grid cell (with a warning).
    """
    if (ydim, xdim) in _PSD_LATLON_DIMS and ydim in da.coords and xdim in da.coords:
        lat = np.asarray(da[ydim], dtype=float)
        lon = np.rad2deg(np.unwrap(np.deg2rad(np.asarray(da[xdim], dtype=float))))
        coslat = np.cos(np.deg2rad(lat))
        dy = _EARTH_RADIUS_KM * np.deg2rad(_regular_spacing(lat, ydim))
        dx = _EARTH_RADIUS_KM * np.deg2rad(_regular_spacing(lon, xdim))
        dx *= float(coslat.mean())
        if coslat.min() < 0.9 * coslat.max():
            warnings.warn(
                f"The {xdim!r} spacing in km varies by "
                f"{100 * (1 - coslat.min() / coslat.max()):.0f}% with latitude "
                f"over the domain ({lat.min():g} to {lat.max():g}); psd uses "
                "its domain mean. Consider regridding to an equal-distance "
                "grid, or pass spacing=(dy, dx).",
                stacklevel=3,
            )
        return dy, dx, "km"

    units = [
        str(da[d].attrs.get("units", "")).strip().lower() if d in da.coords else ""
        for d in (ydim, xdim)
    ]
    if all(u in _M_UNITS | _KM_UNITS for u in units):
        dy, dx = (
            _regular_spacing(np.asarray(da[d], dtype=float), d)
            * (1e-3 if u in _M_UNITS else 1.0)
            for d, u in zip((ydim, xdim), units)
        )
        return dy, dx, "km"

    for latn, lonn in (("lat", "lon"), ("latitude", "longitude")):
        if (
            latn in da.coords
            and lonn in da.coords
            and set(da[latn].dims) == {ydim, xdim}
            and set(da[lonn].dims) == {ydim, xdim}
        ):
            lat = np.deg2rad(np.asarray(da[latn].transpose(ydim, xdim), dtype=float))
            lon = np.deg2rad(np.asarray(da[lonn].transpose(ydim, xdim), dtype=float))
            dy = float(np.nanmean(_haversine_km(lat[1:], lon[1:], lat[:-1], lon[:-1])))
            dx = float(
                np.nanmean(
                    _haversine_km(lat[:, 1:], lon[:, 1:], lat[:, :-1], lon[:, :-1])
                )
            )
            return dy, dx, "km"

    warnings.warn(
        f"No grid spacing found for ({ydim}, {xdim}) (no lat/lon coords, and "
        "no y/x coords with units of m or km); psd assumes square cells and "
        "gives wavenumbers in cycles per grid cell. Pass spacing=(dy, dx) to "
        "set it.",
        stacklevel=3,
    )
    return 1.0, 1.0, "grid cell"


def _psd_bins(
    da: xr.DataArray,
    method: str,
    cutoff: bool,
    spacing: tuple[float, float] | None,
) -> _PsdBins:
    """Radial bins for ``da``'s horizontal grid with the chosen ``method``."""
    ydim, xdim = spatial_dims(da)
    ny, nx = da.sizes[ydim], da.sizes[xdim]
    if method == "cordex":
        return _cordex_bins(ny, nx, cutoff)
    if spacing is not None:
        dy, dx = (float(v) for v in spacing)
        if not (dy > 0 and dx > 0):
            raise ValueError(f"spacing must be positive, got {spacing}")
        units = "km"
    else:
        dy, dx, units = _grid_spacing(da, ydim, xdim)
    return _wavenumber_bins(ny, nx, dy, dx, cutoff, units)


def _psd_time_mean(
    da: xr.DataArray,
    bins: _PsdBins,
    norm_psd: bool,
    time_dim: str = "time",
    fill: str = "mean",
) -> xr.DataArray:
    """
    Time-mean radially averaged PSD of ``da``, lazily if ``da`` is Dask-backed.

    The horizontal dims are found by name (:func:`spatial_dims`) and time is
    ``time_dim``, whatever their position. Returns a DataArray with the
    remaining dims (e.g. ``member``) and their coords, plus a trailing
    ``wavenumber`` dim (with ``wavenumber`` and ``wavelength`` coords if
    ``bins`` carries physical wavenumbers).
    """
    ydim, xdim = spatial_dims(da)
    if time_dim not in da.dims:
        raise ValueError(f"Time dim {time_dim!r} not found in {da.dims}")
    nbins = bins.nbins

    if da.chunks is not None:
        # FFT needs whole spatial fields in each chunk
        da = da.chunk({ydim: -1, xdim: -1, time_dim: "auto"})

    # apply_ufunc moves the core (spatial) dims to the end by name, so the
    # input dim order does not matter.
    per_field = xr.apply_ufunc(
        _psd_fields,
        da,
        kwargs={"r": bins.r, "nr": bins.nr, "nbins": nbins, "fill": fill},
        input_core_dims=[[ydim, xdim]],
        output_core_dims=[["wavenumber"]],
        dask="parallelized",
        output_dtypes=[np.float64],
        dask_gufunc_kwargs={"output_sizes": {"wavenumber": nbins}},
    )
    if norm_psd:
        # Normalise over wavenumbers so each field's spectrum sums to one
        per_field = per_field / per_field.sum("wavenumber")

    out = per_field.mean(time_dim).transpose(..., "wavenumber")
    if bins.wavenumber is not None:
        k = bins.wavenumber
        wavelength = np.divide(1.0, k, out=np.full_like(k, np.inf), where=k > 0)
        out = out.assign_coords(
            wavenumber=("wavenumber", k, {"units": f"cycles per {bins.units}"}),
            wavelength=("wavenumber", wavelength, {"units": bins.units}),
        )
    return out


def _psd_common_mask(
    x0_da: xr.DataArray, x1_da: xr.DataArray, time_dim: str
) -> np.ndarray:
    """
    2D (y, x) mask of grid points that are NaN at any time in x0 OR x1.

    Applying the same mask to both keeps a NaN present in only one dataset
    from showing up as a spectral difference. Computed eagerly: it is small,
    and leaving it lazy would make every chunk of the cube wait for a full
    reduction, so Dask would hold the whole cube in memory.
    """
    masks = []
    for da in (x0_da, x1_da):
        ydim, xdim = spatial_dims(da)
        if time_dim not in da.dims:
            raise ValueError(f"Time dim {time_dim!r} not found in {da.dims}")
        other = [d for d in da.dims if d not in (ydim, xdim)]
        masks.append(np.asarray(da.isnull().any(other).transpose(ydim, xdim)))
    if masks[0].shape != masks[1].shape:
        raise ValueError(
            f"x0 and x1 grids differ: {masks[0].shape} vs {masks[1].shape}"
        )
    return masks[0] | masks[1]


# SPDX-FileCopyrightText: 2026 CORDEX
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 1.
def psd(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var: str,
    season: str | None = None,
    norm_psd: bool = False,
    cutoff: bool = True,
    time_dim: str = "time",
    fill: Literal["mean", "zero", "raise"] = "mean",
    method: Literal["cordex", "wavenumber"] = "cordex",
    spacing: tuple[float, float] | None = None,
) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Compute the power spectral density for x0 and x1 datasets.

    Performs a 2D FFT of every field and radially averages it, then averages
    the spectra over time. The horizontal dims are found by name (see
    :func:`ml_evaluation.transformations.spatial_dims`) and time by
    ``time_dim``, so the dim order does not matter: x1 may be
    ``(member, time, lat, lon)`` or ``(time, member, lat, lon)``.

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset (may carry one extra dim, e.g. ``member``).
    var : str
        Variable name to analyse.
    season : str | None, optional
        Season to filter before computing the PSD.
    norm_psd : bool
        True => normalise psd so sums to one
    cutoff : bool
        True => ignore wavelengths that aren't fully resolved
    time_dim : str, default "time"
        Name of the time dimension averaged over.
    fill : {"mean", "zero", "raise"}, default "mean"
        How NaN grid points are filled before the FFT. A grid point that is
        NaN at any time in x0 or x1 is first masked in both, so the two get
        the same mask. "mean" fills with each field's mean (only changes the
        k=0 bin); "zero" fills with 0.0, only sensible where 0 is the natural
        background (e.g. precipitation), and gives spurious high-wavenumber
        power at the mask edge otherwise (e.g. ~290 K steps for
        temperature); "raise" raises ValueError if either dataset has NaN.
    method : {"cordex", "wavenumber"}, default "cordex"
        How the 2D spectrum is binned radially.

        - "cordex": the original CORDEX code. Bins by integer pixel distance
          from the array centre, and with ``cutoff`` keeps
          ``min(ny, nx) // 2`` bins. On a rectangular grid the same bin mixes
          different physical scales along x and y. No wavenumber coord.
        - "wavenumber": bins by true wavenumber ``hypot(ky, kx)`` from
          ``fftfreq`` with the physical grid spacing, in bins one fundamental
          of the shorter domain side wide. With ``cutoff`` it stops at the
          lower Nyquist wavenumber (``min(ny, nx) // 2 + 1`` bins for equal
          spacing). Adds ``wavenumber`` (cycles per km) and ``wavelength``
          (km) coords. The spacing comes from the coords (see ``spacing``).
    spacing : tuple of float, optional
        ``(dy, dx)`` grid spacing in km for ``method="wavenumber"``. If None,
        it is taken from the coords: (rotated) lat/lon in degrees (``dx`` at
        the domain-mean ``cos(lat)``, with a warning if that varies by more
        than 10 %), y/x in m or km, or 2-D lat/lon auxiliary coords; failing
        those, square cells of one grid cell (with a warning). Taken from x0
        and used for both datasets.

    Returns
    -------
    tuple of xr.Dataset
        Power spectral densities for x0 and x1, with a ``wavenumber`` dim
        plus any other non-time, non-horizontal dims (and their coords).

    Raises
    ------
    ValueError
        If x1 has more than one extra dim, ``time_dim`` is missing, ``fill``
        or ``method`` is unknown, ``spacing`` is given with "cordex" or is
        not positive, the grids differ, every grid point is masked, or
        ``fill="raise"`` and there is NaN.
    """
    if fill not in _PSD_FILL_OPTIONS:
        raise ValueError(f"fill must be one of {_PSD_FILL_OPTIONS}, got {fill!r}")
    if method not in _PSD_METHODS:
        raise ValueError(f"method must be one of {_PSD_METHODS}, got {method!r}")
    if spacing is not None and method != "wavenumber":
        raise ValueError("spacing is only used with method='wavenumber'")

    extra_dim = set(x1.dims) - set(x0.dims)
    if len(extra_dim) > 1:
        raise ValueError(_ERR_EXTRA_DIMS)

    x0_da = filter_by_monthseason(x0, season)[var]
    x1_da = filter_by_monthseason(x1, season)[var]

    # Same NaN mask for x0 and x1 (static over time and members)
    mask = _psd_common_mask(x0_da, x1_da, time_dim)
    if mask.any():
        if fill == "raise":
            raise ValueError(
                f"{int(mask.sum())} grid points are NaN in x0 or x1 and fill='raise'"
            )
        if mask.all():
            raise ValueError("Every grid point is NaN in x0 or x1")
        masked = []
        for da in (x0_da, x1_da):
            keep = xr.DataArray(~mask, dims=spatial_dims(da))
            masked.append(da.where(keep))
        x0_da, x1_da = masked

    # One binning, from x0's grid, for both (same shape checked by the mask)
    bins = _psd_bins(x0_da, method, cutoff, spacing)

    # Lazy, chunk-wise computation: each task FFTs one 2D field at a time and
    # the time mean is a Dask reduction, so the full (time, lat, lon) cube is
    # never gathered on one worker nor held as complex FFT output in memory.
    psd_x0_ds, psd_x1_ds = (
        _psd_time_mean(
            da, bins, norm_psd=norm_psd, time_dim=time_dim, fill=fill
        ).to_dataset(name=var)
        for da in (x0_da, x1_da)
    )

    return psd_x0_ds, psd_x1_ds


# SPDX-FileCopyrightText: 2026 CORDEX
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 1.
def ralsd(psd_x0: xr.Dataset, psd_x1: xr.Dataset, var: str) -> xr.Dataset:
    """
    Compute the Radially Averaged Log Spectral Distance (RALSD).

    RALSD measures the distance between two radially averaged power spectra
    in log space. Lower values indicate better agreement.

    Parameters
    ----------
    psd_x0 : xr.Dataset
        Power spectral density of the ground truth (as returned by psd function).
    psd_x1 : xr.Dataset
        Power spectral density of the prediction (as returned by psd function).
    var : str
        Variable name to analyse.

    Returns
    -------
    xr.Dataset
        Scalar RALSD value.
    """
    ratio = psd_x0[var] / psd_x1[var].clip(min=1e-30)
    log_ratio = 10.0 * np.log10(ratio.clip(min=1e-30))
    log_ratio_da = cast(xr.DataArray, log_ratio)
    res = xr.Dataset({var: np.sqrt((log_ratio_da**2).mean(dim="wavenumber"))})

    return res


# Latitude-like dimension names on which the grid is regular in (rotated)
# spherical coordinates, so that cell area is proportional to cos(latitude).
_SPHERICAL_LAT_DIMS = ("lat", "latitude", "rlat")


def _spherical_weights(da: xr.DataArray, sdims: tuple[str, ...]) -> xr.DataArray:
    """
    Spherical (area) weights over the horizontal dimensions of ``da``.

    For grids regular in (rotated) latitude/longitude -- horizontal dims
    lat/lon, latitude/longitude or rlat/rlon -- the cell area is proportional
    to cos(latitude of the grid's own coordinate system), so the weight is
    cos of the 1-D latitude-like dimension coordinate. For projected grids
    (y/x, e.g. Lambert conformal) cells are approximately equal-area and
    uniform weights are returned.

    Parameters
    ----------
    da : xr.DataArray
        Field whose horizontal grid defines the weights.
    sdims : tuple of str
        Horizontal dimension names of ``da`` (from ``spatial_dims``).

    Returns
    -------
    xr.DataArray
        Non-negative weights over the latitude-like dim (broadcast against the
        other horizontal dim), or a scalar 1.0 DataArray for uniform weights.
    """
    for dim in sdims:
        if dim in _SPHERICAL_LAT_DIMS and dim in da.coords:
            return cast(xr.DataArray, np.cos(np.deg2rad(da[dim]))).clip(min=0.0)
    return xr.DataArray(1.0)


def _welch_segment_params(
    ntime: int, nperseg: int | None, noverlap: int | None
) -> tuple[int, int]:
    """
    Resolve the Welch segment length and overlap as scipy.signal.welch does.

    Parameters
    ----------
    ntime : int
        Length of the time series.
    nperseg : int or None
        Requested segment length (scipy default 256 when None).
    noverlap : int or None
        Requested overlap (scipy default nperseg // 2 when None).

    Returns
    -------
    tuple[int, int]
        The (nperseg, noverlap) actually used.
    """
    if nperseg is None:
        nperseg = 256
    if nperseg < 1:
        raise ValueError("nperseg must be a positive integer")
    if nperseg > ntime:
        warnings.warn(
            f"nperseg = {nperseg} is greater than input length = {ntime}, "
            f"using nperseg = {ntime}",
            stacklevel=3,
        )
        nperseg = ntime
    if noverlap is None:
        noverlap = nperseg // 2
    if noverlap >= nperseg:
        raise ValueError("noverlap must be less than nperseg.")
    return nperseg, noverlap


def _welch_segment_fft(
    x: np.ndarray,
    nperseg: int,
    noverlap: int,
    win: np.ndarray,
    detrend: str | bool,
) -> np.ndarray:
    """
    One-sided FFTs of the detrended, windowed Welch segments of x.

    Segments are taken along the last axis exactly as scipy.signal.welch
    takes them (no padding or boundary extension). The result has shape
    ``x.shape[:-1] + (nsegments, nperseg // 2 + 1)``.

    Parameters
    ----------
    x : np.ndarray
        Input with time on the last axis (computed in float64).
    nperseg : int
        Segment length.
    noverlap : int
        Points of overlap between segments.
    win : np.ndarray
        Window of length nperseg.
    detrend : str or bool
        "constant", "linear" or False.

    Returns
    -------
    np.ndarray
        Complex segment spectra.
    """
    x = np.asarray(x, dtype=np.float64)
    step = nperseg - noverlap
    # Strided view: no copy until the detrend below
    seg = np.lib.stride_tricks.sliding_window_view(x, nperseg, axis=-1)[..., ::step, :]
    if detrend == "constant":
        seg = seg - seg.mean(axis=-1, keepdims=True)
    elif detrend == "linear":
        # Closed-form least-squares line (as scipy.signal.detrend) on a centred
        # time axis; unlike scipy it lets NaN propagate instead of raising.
        t = np.arange(nperseg, dtype=np.float64) - (nperseg - 1) / 2.0
        denom = t @ t
        slope = (seg @ t)[..., None] / denom if denom > 0 else 0.0
        seg = seg - seg.mean(axis=-1, keepdims=True) - slope * t
    elif detrend is False or detrend is None:
        seg = seg.copy()
    else:
        raise ValueError(f"Unsupported detrend: {detrend!r}")
    seg *= win
    return sp.fft.rfft(seg, axis=-1)


def _welch_chunk(
    da: xr.DataArray,
    whole_dims: set[Hashable],
    mem_factor: int,
) -> xr.DataArray:
    """
    Rechunk ``da`` for a blockwise Welch estimate.

    ``whole_dims`` (always the time dim, which Welch needs entire) become
    single chunks; the remaining dims are auto-chunked against
    ``array.chunk-size // mem_factor`` (at least 1 MiB), because the
    overlapping segments and their complex FFTs hold several times the
    input, so an input chunk of the usual size would blow worker memory.

    Parameters
    ----------
    da : xr.DataArray
        Array to rechunk.
    whole_dims : set
        Dims to keep in a single chunk.
    mem_factor : int
        Approximate peak task memory as a multiple of the input chunk.

    Returns
    -------
    xr.DataArray
        The rechunked array.
    """
    import dask
    from dask.utils import parse_bytes

    limit = parse_bytes(dask.config.get("array.chunk-size")) // mem_factor
    with dask.config.set({"array.chunk-size": max(limit, 1 << 20)}):
        return da.chunk({d: (-1 if d in whole_dims else "auto") for d in da.dims})


def _welch_psd_block(
    x: np.ndarray,
    fs: float,
    nperseg: int,
    noverlap: int,
    win: np.ndarray,
    detrend: str | bool,
) -> np.ndarray:
    """
    One-sided Welch PSD (density scaling, mean over segments) along the last axis.

    Equal to ``scipy.signal.welch(x, fs, ...)[1]`` but NaN-safe with linear
    detrending and always computed in float64.

    Parameters
    ----------
    x : np.ndarray
        Input with time on the last axis.
    fs : float
        Sampling frequency.
    nperseg, noverlap : int
        Resolved segment length and overlap (see _welch_segment_params).
    win : np.ndarray
        Window of length nperseg.
    detrend : str or bool
        "constant", "linear" or False.

    Returns
    -------
    np.ndarray
        PSD with shape ``x.shape[:-1] + (nperseg // 2 + 1,)``.
    """
    fx = _welch_segment_fft(x, nperseg, noverlap, win, detrend)
    pxx = (fx.real**2 + fx.imag**2).mean(axis=-2)
    pxx /= fs * (win @ win)
    # One-sided: fold negative-frequency power onto every bin except DC
    # (and Nyquist, which has no mirror, when nperseg is even)
    pxx[..., 1 : None if nperseg % 2 else -1] *= 2.0
    return pxx


def _chunk_for_welch(
    x0_da: xr.DataArray,
    x1_da: xr.DataArray,
    time_dim: str,
    extra_dims: set[Hashable],
) -> tuple[xr.DataArray, xr.DataArray]:
    """
    Rechunk a (x0, x1) pair for a blockwise Welch cross-spectral estimate.

    Time becomes a single chunk (Welch needs whole series) and x1's extra
    (member) dim stays whole, so x0's spectra are shared by all members of
    a block. The remaining dims are auto-chunked against a budget well below
    ``array.chunk-size``: the segment FFTs hold several times the input, so
    an input chunk of the usual size would blow the worker memory. x0 then
    reuses x1's chunks on the shared dims, so no extra rechunk is needed to
    align the blocks.

    Parameters
    ----------
    x0_da, x1_da : xr.DataArray
        Reference and comparison arrays (x1 may carry one extra dim).
    time_dim : str
        Name of the time dimension.
    extra_dims : set
        Dims of x1 that are absent from x0.

    Returns
    -------
    tuple[xr.DataArray, xr.DataArray]
        The rechunked (x0, x1).
    """
    # Peak per-task memory is ~ 2 inputs x (overlapping segments + complex
    # FFTs + float64 upcast), roughly 8x one input chunk
    x1_da = _welch_chunk(x1_da, {time_dim, *extra_dims}, mem_factor=8)
    x0_da = x0_da.chunk(
        {
            d: (-1 if d == time_dim else x1_da.variable.chunksizes.get(d, "auto"))
            for d in x0_da.dims
        }
    )
    return x0_da, x1_da


def temporal_psd(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var: str,
    season: str | None = None,
    time_dim: str = "time",
    fs: float = 1.0,
    nperseg: int | None = None,
    noverlap: int | None = None,
    window: str = "hann",
    detrend: str | bool = "constant",
    norm_psd: bool = False,
    spatial_mean: bool = True,
    weights: xr.DataArray | None = None,
) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Compute the temporal power spectral density for x0 and x1 datasets.

    Temporal analogue of :func:`psd`: rather than a 2D FFT over (lat, lon)
    radially averaged into wavenumbers, a Welch estimate of the PSD is taken
    along the time axis of every grid-point (and member) time series. The
    per-point spectra are then (optionally) averaged over space with
    spherical weights, giving one spectrum per member. The output can be
    compared with :func:`ralsd` after renaming ``frequency`` to
    ``wavenumber``.

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset (may carry one extra member dimension).
    var : str
        Variable name to analyse.
    season : str | None, optional
        Season/month to filter before computing the PSD. Note the filtered
        series concatenates non-contiguous periods across years, which adds
        spurious power at the joins; prefer ``None`` for spectral analysis.
    time_dim : str, default "time"
        Name of the time dimension.
    fs : float, default 1.0
        Sampling frequency. With the default the frequency coordinate is in
        cycles per time step (e.g. cycles/day for daily data).
    nperseg : int or None, optional
        Welch segment length; scipy default (256, or the series length if
        shorter) when None. For daily data, a multiple of 365 resolves the
        annual cycle.
    noverlap : int or None, optional
        Points of overlap between segments; scipy default (nperseg // 2).
    window : str, default "hann"
        Welch window.
    detrend : str or bool, default "constant"
        Welch per-segment detrending ("constant", "linear" or False).
    norm_psd : bool, default False
        True => normalise each spectrum so it sums to one over frequency.
    spatial_mean : bool, default True
        True => spherically weighted mean over the horizontal dims; False
        returns the per-grid-point spectra.
    weights : xr.DataArray or None, optional
        Explicit horizontal weights (e.g. cell areas) to use instead of the
        default spherical weights in the spatial mean.

    Returns
    -------
    tuple of xr.Dataset
        Temporal power spectral densities for x0 and x1, with a
        ``frequency`` dimension (plus ``member`` for an ensemble x1, and the
        horizontal dims if ``spatial_mean`` is False).

    Notes
    -----
    Grid points containing NaN (e.g. masked ocean) yield NaN spectra and are
    excluded from the spatial mean.
    """
    x0_da = filter_by_monthseason(x0, season)[var]
    x1_da = filter_by_monthseason(x1, season)[var]

    nperseg, noverlap = _welch_segment_params(x0_da.sizes[time_dim], nperseg, noverlap)
    freqs = sp.fft.rfftfreq(nperseg, d=1.0 / fs)
    win = sp.signal.get_window(window, nperseg)

    def _apply(da: xr.DataArray) -> xr.DataArray:
        if da.chunks is not None:
            # Welch needs the whole time axis per chunk; the other dims are
            # shrunk so segments + FFTs (~4x the input) fit in memory.
            da = _welch_chunk(da, {time_dim}, mem_factor=4)
        out = xr.apply_ufunc(
            _welch_psd_block,
            da,
            input_core_dims=[[time_dim]],
            output_core_dims=[["frequency"]],
            kwargs=dict(
                fs=fs, nperseg=nperseg, noverlap=noverlap, win=win, detrend=detrend
            ),
            dask="parallelized",
            output_dtypes=[np.float64],
            dask_gufunc_kwargs={"output_sizes": {"frequency": freqs.size}},
        ).assign_coords(frequency=freqs)
        if norm_psd:
            out = out / out.sum("frequency")
        if spatial_mean:
            sdims = spatial_dims(da)
            w = _spherical_weights(da, sdims) if weights is None else weights
            out = out.weighted(w.fillna(0.0)).mean(dim=list(sdims))
        return out

    psd_x0_ds = xr.Dataset({var: _apply(x0_da).rename("PSD_x0")})
    psd_x1_ds = xr.Dataset({var: _apply(x1_da).rename("PSD_x1")})

    return psd_x0_ds, psd_x1_ds


def temporal_lsd(
    psd_x0: xr.Dataset,
    psd_x1: xr.Dataset,
    var: str,
    drop_zero_frequency: bool = True,
) -> xr.Dataset:
    """
    Compute the Log Spectral Distance (LSD) between two temporal power spectra.

    Temporal analogue of :func:`ralsd`: the root-mean-square over frequency of
    the difference between the two spectra in decibels,

        LSD = sqrt( mean_f [ 10 log10( P_x0(f) / P_x1(f) ) ]^2 )

    Lower values indicate better agreement.

    Parameters
    ----------
    psd_x0 : xr.Dataset
        Temporal power spectral density of the ground truth (as returned by
        :func:`temporal_psd`).
    psd_x1 : xr.Dataset
        Temporal power spectral density of the prediction (as returned by
        :func:`temporal_psd`).
    var : str
        Variable name to analyse.
    drop_zero_frequency : bool, default True
        True => exclude the f = 0 bin. With Welch's per-segment detrending
        the zero-frequency power is close to zero and noise-dominated, so
        its log ratio can dominate the distance.

    Returns
    -------
    xr.Dataset
        LSD, with any remaining non-frequency dims (e.g. ``member``, or the
        horizontal dims if the spectra were computed with
        ``spatial_mean=False``).
    """
    p0 = psd_x0[var]
    p1 = psd_x1[var]
    if drop_zero_frequency:
        p0 = p0.sel(frequency=p0["frequency"] > 0)
        p1 = p1.sel(frequency=p1["frequency"] > 0)

    ratio = p0 / p1.clip(min=1e-30)
    log_ratio = cast(xr.DataArray, 10.0 * np.log10(ratio.clip(min=1e-30)))
    res = xr.Dataset({var: np.sqrt((log_ratio**2).mean(dim="frequency"))})

    return res


def temporal_coherence(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var: str,
    season: str | None = None,
    time_dim: str = "time",
    fs: float = 1.0,
    nperseg: int | None = None,
    noverlap: int | None = None,
    window: str = "hann",
    detrend: str | bool = "constant",
    aggregate: bool = True,
    weights: xr.DataArray | None = None,
) -> xr.Dataset:
    """
    Compute the temporal magnitude-squared coherence between x0 and x1.

    At each member e, frequency f and grid point (i, j) the coherence
    (eq. 23 of [1]_) is

        gamma^2_{e,f,i,j} = |S^{x0 x1}|^2 / (S^{x0 x0} S^{x1 x1})

    where S are Welch estimates of the (cross-)spectral densities of the time
    series at (e, i, j). Values lie in [0, 1]: 0 means no consistent phase or
    amplitude relationship between the two series at that frequency, 1 a
    perfect linear relationship. With ``aggregate`` the coherence is then
    summarised per member and frequency as the spatial mean

        gamma^2_{e,f} = sum_{i,j} w_{i,j} gamma^2_{e,f,i,j}

    with (normalised) spherical weights over (i, j), as in eq. 24 of [1]_
    but without averaging over members.

    Parameters
    ----------
    x0 : xr.Dataset
        Reference dataset. If it has no member dimension it is compared with
        every member of x1; if both share a member dimension, members are
        paired.
    x1 : xr.Dataset
        Comparison dataset (may carry one extra member dimension). Its time
        coordinate must match x0's exactly.
    var : str
        Variable name to analyse.
    season : str | None, optional
        Season/month to filter before computing. Note the filtered series
        concatenates non-contiguous periods across years; prefer ``None``.
    time_dim : str, default "time"
        Name of the time dimension.
    fs : float, default 1.0
        Sampling frequency (default: frequency in cycles per time step).
    nperseg : int or None, optional
        Welch segment length; scipy default when None. Must be smaller than
        the series length for a meaningful coherence (a single segment gives
        gamma^2 = 1 identically).
    noverlap : int or None, optional
        Points of overlap between segments; scipy default (nperseg // 2).
    window : str, default "hann"
        Welch window.
    detrend : str or bool, default "constant"
        Welch per-segment detrending ("constant", "linear" or False).
    aggregate : bool, default True
        True => return the weighted mean over the horizontal dims only,
        with dims (member, frequency) (or (frequency,) if there is no member
        dim). False => return the per-point coherence (eq. 23 of [1]_).
    weights : xr.DataArray or None, optional
        Explicit horizontal weights (e.g. cell areas) to use instead of the
        default spherical weights.

    Returns
    -------
    xr.Dataset
        Coherence, dims (member, frequency) if aggregated, else
        (member, lat, lon, frequency) or similar.

    Raises
    ------
    ValueError
        If x1 has more than one extra dimension relative to x0, or the time
        coordinates of x0 and x1 differ.

    Notes
    -----
    Grid points where either series contains NaN, or is constant (zero
    power, e.g. never-raining points), give NaN coherence and are excluded
    from the spatial mean.

    The Welch estimate is biased high for unrelated series: its noise floor
    is roughly 1 / (number of averaged segments), so shorter ``nperseg``
    lowers the floor at the cost of frequency resolution.

    References
    ----------
    .. [1] Stamatelopoulos, S., Wang, M., Lopez-Gomez, I., Zepeda-Nunez, L.,
       Wan, Z. Y., Carver, R., Sha, F., & Sapsis, T. P. (2026). DySCo:
       Dynamically consistent data-driven downscaling of extremes in climate
       projections. arXiv preprint arXiv:2608.21998.
    """
    extra_dim = set(x1[var].dims) - set(x0[var].dims)
    if len(extra_dim) > 1:
        raise ValueError(_ERR_EXTRA_DIMS)

    x0_da = filter_by_monthseason(x0, season)[var]
    x1_da = filter_by_monthseason(x1, season)[var]

    if not x0_da[time_dim].equals(x1_da[time_dim]):
        raise ValueError(
            f"Error: x0 and x1 must share the same {time_dim} coordinate "
            "(align them first, e.g. with transformations.align_dims)"
        )

    nperseg, noverlap = _welch_segment_params(x0_da.sizes[time_dim], nperseg, noverlap)
    freqs = sp.fft.rfftfreq(nperseg, d=1.0 / fs)
    win = sp.signal.get_window(window, nperseg)

    if x0_da.chunks is not None or x1_da.chunks is not None:
        x0_da, x1_da = _chunk_for_welch(x0_da, x1_da, time_dim, extra_dim)

    def _coh_block(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # a and b broadcast against each other (x0 has a length-1 member axis
        # when only x1 carries members): each segment FFT is taken once, so
        # x0's spectrum is shared by every member instead of recomputed.
        fa = _welch_segment_fft(a, nperseg, noverlap, win, detrend)
        fb = _welch_segment_fft(b, nperseg, noverlap, win, detrend)
        # Averages over segments (axis -2). Welch's density scaling and
        # one-sided doubling multiply Sxy, Sxx and Syy alike and cancel.
        sxy = np.einsum("...sf,...sf->...f", fa.conj(), fb)
        sxx = np.einsum("...sf,...sf->...f", fa.conj(), fa).real
        syy = np.einsum("...sf,...sf->...f", fb.conj(), fb).real
        with np.errstate(divide="ignore", invalid="ignore"):
            cxy = (sxy.real**2 + sxy.imag**2) / (sxx * syy)
        # Rounding can push exactly-coherent values a few ulps outside [0, 1]
        # (NaNs are preserved by np.clip)
        return np.clip(cxy, 0.0, 1.0)

    coh = xr.apply_ufunc(
        _coh_block,
        x0_da,
        x1_da,
        input_core_dims=[[time_dim], [time_dim]],
        output_core_dims=[["frequency"]],
        join="exact",
        dask="parallelized",
        output_dtypes=[np.float64],
        dask_gufunc_kwargs={"output_sizes": {"frequency": freqs.size}},
    ).assign_coords(frequency=freqs)

    sdims = spatial_dims(coh)
    if aggregate:
        w = _spherical_weights(coh, sdims) if weights is None else weights
        # Spatial mean only: member (and any other non-spatial) dims are kept
        coh = coh.weighted(w.fillna(0.0)).mean(dim=list(sdims))
        coh = coh.transpose(..., "frequency")
    else:
        coh = coh.transpose(..., *sdims, "frequency")

    return xr.Dataset({var: coh.rename("coherence")})


def _restore_output_coords(
    out: xr.Dataset, source: xr.DataArray, output_dims: list[Hashable]
) -> None:
    """
    Copy onto ``out`` every coordinate of ``source`` that lies on ``output_dims``.

    This keeps dimension coordinates as well as auxiliary ones such as 2D
    ``lat(y, x)`` / ``lon(y, x)`` on curvilinear grids and scalar coordinates,
    and drops any coordinate that depends on a reduced dimension.

    Parameters
    ----------
    out : xr.Dataset
        Output dataset, modified in place.
    source : xr.DataArray
        Array whose coordinates are copied.
    output_dims : list of Hashable
        Dimensions kept in ``out``.
    """
    keep = set(output_dims)
    for name, coord in source.coords.items():
        if set(coord.dims) <= keep:
            out.coords[name] = coord


_PDF_DISTANCES = ("pss", "jsd", "fcss", "lhd", "alhd", "wdh", "wd")


def _pdf_metric_from_counts(
    pfreq: np.ndarray,
    qfreq: np.ndarray,
    bins_arr: np.ndarray,
    typedistance: str,
    min_freq: int = 10,
) -> float:
    """
    Histogram-based distribution metric from 1D bin counts.

    Reproduces np.histogram(..., density=True) from raw counts, so the counts
    can come from np.histogram or from a chunked dask.array.histogram.
    Supports 'pss', 'jsd', 'fcss', 'lhd', 'alhd', 'wdh' (not 'wd').
    'wdh' is NaN if either array has no counts.
    """
    pfreq = np.asarray(pfreq)
    qfreq = np.asarray(qfreq)
    db = np.array(np.diff(bins_arr), float)
    # Same as np.histogram density=True
    phist = pfreq / db / pfreq.sum()
    qhist = qfreq / db / qfreq.sum()

    # Normalise so sums to 1
    phist = phist / phist.sum()
    qhist = qhist / qhist.sum()

    bin_centres = (bins_arr[:-1] + bins_arr[1:]) / 2

    if typedistance == "pss":
        return float(np.sum(np.minimum(phist, qhist)))

    if typedistance == "jsd":
        return float(jensenshannon(phist, qhist))

    if typedistance == "fcss":
        # Contribution to mean
        p_contrib = phist * bin_centres
        q_contrib = qhist * bin_centres
        # Fractional contribution to mean
        p_fcontrib = p_contrib / np.sum(p_contrib)
        q_fcontrib = q_contrib / np.sum(q_contrib)
        return float(np.sum(np.abs(q_fcontrib - p_fcontrib)))

    if typedistance in ("lhd", "alhd"):
        # Add small epsilon to avoid log(0)
        # and filter out bins that contain too few values
        eps = 1e-10
        valid_bins = (pfreq > min_freq) & (qfreq > min_freq)
        phist[~valid_bins] = np.nan
        qhist[~valid_bins] = np.nan
        phist = np.clip(phist, eps, None)
        qhist = np.clip(qhist, eps, None)
        # Logarithmic histogram distance, ignoring sparse bins
        if typedistance == "lhd":
            log_diff = (10.0 * (np.log10(phist) - np.log10(qhist))) ** 2
            return float(np.sqrt(np.nanmean(log_diff)))
        log_diff = 10.0 * np.abs(np.log10(phist) - np.log10(qhist))
        return float(np.nanmean(log_diff))

    if typedistance == "wdh":
        # scipy raises on NaN weights, i.e. if no values fall inside the bins
        if not (np.isfinite(phist).all() and np.isfinite(qhist).all()):
            return float("nan")
        # scipy's wasserstein_distance accepts weighted samples:
        # pass bin centers as "samples" and normalized counts as weights
        return float(
            scipy_wasserstein_distance(
                bin_centres, bin_centres, u_weights=phist, v_weights=qhist
            )
        )

    raise ValueError(f"Error: typedistance not supported from counts: {typedistance}")


def _resolve_numpy_pdf_bins(
    arr0: np.ndarray,
    arr1: np.ndarray,
    bins_arr: np.ndarray | None,
    nbins: int,
    bin_target_only: bool,
) -> np.ndarray:
    """
    Validate explicit bin edges or construct uniform edges from NumPy arrays.

    Parameters
    ----------
    arr0 : np.ndarray
        Target array.
    arr1 : np.ndarray
        Prediction array.
    bins_arr : np.ndarray | None
        Explicit bin edges if supplied.
    nbins : int
        Number of bins when ``bins_arr`` is None.
    bin_target_only : bool
        If True, fit min/max strictly to ``arr0``; else use both arrays.

    Returns
    -------
    np.ndarray
        One-dimensional bin edge array of length ``nbins + 1``.
    """
    if isinstance(bins_arr, np.ndarray):
        return bins_arr
    if nbins < 1:
        raise ValueError(f"Error: nbins not a positive integer: {nbins}")
    nbins_int = int(nbins)
    if bin_target_only:
        arr_min = np.nanmin(arr0)
        arr_max = np.nanmax(arr0)
    else:
        arr_min = np.array([np.nanmin(arr0), np.nanmin(arr1)]).min()
        arr_max = np.array([np.nanmax(arr0), np.nanmax(arr1)]).max()
    return np.linspace(arr_min, arr_max, nbins_int + 1)


def _compute_dask_bin_edges(
    t_data: Any,
    p_data: Any,
    bins_arr: np.ndarray | None,
    nbins: int,
    bin_target_only: bool,
) -> np.ndarray:
    """
    Compute global uniform bin edges over Dask arrays without gathering data.

    Parameters
    ----------
    t_data : Any
        Target ``dask.array.Array``.
    p_data : Any
        Prediction ``dask.array.Array``.
    bins_arr : np.ndarray | None
        Explicit bin edges if supplied.
    nbins : int
        Number of uniform bins when ``bins_arr`` is None.
    bin_target_only : bool
        If True, fit range to ``t_data`` only; else combine both arrays.

    Returns
    -------
    np.ndarray
        One-dimensional bin edge array.
    """
    if isinstance(bins_arr, np.ndarray):
        return bins_arr
    if nbins < 1:
        raise ValueError(f"Error: nbins not a positive integer: {nbins}")
    import dask

    if bin_target_only:
        arr_min, arr_max = dask.compute(np.nanmin(t_data), np.nanmax(t_data))
    else:
        t_min, t_max, p_min, p_max = dask.compute(
            np.nanmin(t_data),
            np.nanmax(t_data),
            np.nanmin(p_data),
            np.nanmax(p_data),
        )
        arr_min, arr_max = min(t_min, p_min), max(t_max, p_max)
    return np.linspace(arr_min, arr_max, int(nbins) + 1)


def _axis0_counts(arr: np.ndarray, bins_arr: np.ndarray) -> np.ndarray:
    """
    Histogram counts of ``arr`` along axis 0.

    Parameters
    ----------
    arr : np.ndarray
        Array with sample axis at position 0.
    bins_arr : np.ndarray
        Histogram bin edges.

    Returns
    -------
    np.ndarray
        Bin counts, with the bins along axis 0.
    """
    return np.apply_along_axis(lambda a: np.histogram(a, bins=bins_arr)[0], 0, arr)


def _normalize_axis0_counts(freq: np.ndarray, bins_arr: np.ndarray) -> np.ndarray:
    """
    Convert axis-0 bin counts to probabilities summing to 1 along axis 0.

    Parameters
    ----------
    freq : np.ndarray
        Bin counts, with the bins along axis 0.
    bins_arr : np.ndarray
        Histogram bin edges.

    Returns
    -------
    np.ndarray
        Normalized histograms (NaN where a point has no counts).
    """
    db = np.array(np.diff(bins_arr), float).reshape(-1, *([1] * (freq.ndim - 1)))
    # Same as np.histogram density=True
    hist = freq / db / freq.sum(axis=0)
    return hist / hist.sum(axis=0)


def _axis0_lhd_metric(
    pfreq: np.ndarray,
    qfreq: np.ndarray,
    phist: np.ndarray,
    qhist: np.ndarray,
    min_freq: int,
    *,
    absolute: bool,
) -> np.ndarray:
    """
    Compute axis-0 logarithmic histogram distance (LHD or ALHD).

    Parameters
    ----------
    pfreq : np.ndarray
        Target bin counts along axis 0.
    qfreq : np.ndarray
        Prediction bin counts along axis 0.
    phist : np.ndarray
        Normalized target histograms along axis 0.
    qhist : np.ndarray
        Normalized prediction histograms along axis 0.
    min_freq : int
        Minimum bin count threshold for sparse-bin masking.
    absolute : bool
        If True, compute ALHD (mean absolute log diff); else RMS LHD.

    Returns
    -------
    np.ndarray
        Per-point LHD or ALHD values.
    """
    eps = 1e-10
    valid_bins = (pfreq > min_freq) & (qfreq > min_freq)
    p_clean = np.where(valid_bins, phist, np.nan)
    q_clean = np.where(valid_bins, qhist, np.nan)
    p_clean = np.clip(p_clean, eps, None)
    q_clean = np.clip(q_clean, eps, None)
    if absolute:
        log_diff = 10.0 * np.abs(np.log10(p_clean) - np.log10(q_clean))
        return np.nanmean(log_diff, axis=0).astype(float)
    log_diff = (10.0 * (np.log10(p_clean) - np.log10(q_clean))) ** 2
    return np.sqrt(np.nanmean(log_diff, axis=0)).astype(float)


def _axis0_wdh_metric(
    phist: np.ndarray,
    qhist: np.ndarray,
    bins_arr: np.ndarray,
    out_shape: tuple[int, ...],
) -> np.ndarray:
    """
    Compute axis-0 histogram-weighted Wasserstein distance.

    Parameters
    ----------
    phist : np.ndarray
        Normalized target histograms along axis 0.
    qhist : np.ndarray
        Normalized prediction histograms along axis 0.
    bins_arr : np.ndarray
        Histogram bin edges.
    out_shape : tuple[int, ...]
        Trailing spatial/output shape ``arr0.shape[1:]``.

    Returns
    -------
    np.ndarray
        Array of Wasserstein distances reshaped to ``out_shape``.
    """
    bin_centres = (bins_arr[:-1] + bins_arr[1:]) / 2
    n_pts = int(np.prod(out_shape))
    dist_out = np.full(n_pts, np.nan)
    phist_flat = phist.reshape([phist.shape[0], n_pts])
    qhist_flat = qhist.reshape([qhist.shape[0], n_pts])
    valid_pts = np.isfinite(phist_flat).all(axis=0) & np.isfinite(qhist_flat).all(
        axis=0
    )
    for ii in np.flatnonzero(valid_pts):
        dist_out[ii] = scipy_wasserstein_distance(
            bin_centres,
            bin_centres,
            u_weights=phist_flat[:, ii],
            v_weights=qhist_flat[:, ii],
        )
    return dist_out.reshape(out_shape)


def _nan_wasserstein(arr0: np.ndarray, arr1: np.ndarray) -> float:
    """
    Exact Wasserstein distance between the valid values of two 1D arrays.

    NaNs are dropped from each array separately, as the histogram-based metrics
    do. NaN if either array has no valid values.
    """
    arr0 = arr0[~np.isnan(arr0)]
    arr1 = arr1[~np.isnan(arr1)]
    if arr0.size == 0 or arr1.size == 0:
        return float("nan")
    return float(scipy_wasserstein_distance(arr0, arr1))


def _axis0_wd_metric(arr0: np.ndarray, arr1: np.ndarray) -> np.ndarray:
    """
    Compute the exact Wasserstein distance along axis 0 (no binning).

    Parameters
    ----------
    arr0 : np.ndarray
        Target array with sample axis at position 0.
    arr1 : np.ndarray
        Prediction array with matching shape.

    Returns
    -------
    np.ndarray
        Array of Wasserstein distances of shape ``arr0.shape[1:]``.
    """
    n_pts = int(np.prod(arr0.shape[1:]))
    dist_out = np.zeros(n_pts)
    arr0_flat_2d = arr0.reshape(arr0.shape[0], n_pts)
    arr1_flat_2d = arr1.reshape(arr1.shape[0], n_pts)
    for jj in range(n_pts):
        dist_out[jj] = _nan_wasserstein(arr0_flat_2d[:, jj], arr1_flat_2d[:, jj])
    return dist_out.reshape(arr0.shape[1:])


def _axis0_metrics_from_counts(
    pfreq: np.ndarray,
    qfreq: np.ndarray,
    bins_arr: np.ndarray,
    typedistances: Sequence[str],
    min_freq: int,
) -> dict[str, np.ndarray]:
    """
    Compute histogram-based metrics from bin counts along axis 0.

    Parameters
    ----------
    pfreq : np.ndarray
        Target bin counts, with the bins along axis 0.
    qfreq : np.ndarray
        Prediction bin counts, same shape as ``pfreq``.
    bins_arr : np.ndarray
        Histogram bin edges.
    typedistances : Sequence[str]
        Metric identifiers (all but ``'wd'``).
    min_freq : int
        Sparse-bin frequency threshold for LHD/ALHD.

    Returns
    -------
    dict[str, np.ndarray]
        Array of shape ``pfreq.shape[1:]`` per entry of ``typedistances``.
    """
    phist = _normalize_axis0_counts(pfreq, bins_arr)
    qhist = _normalize_axis0_counts(qfreq, bins_arr)

    def _metric(name: str) -> np.ndarray:
        if name == "pss":
            return np.sum(np.minimum(phist, qhist), axis=0).astype(float)
        if name == "jsd":
            return np.asarray(jensenshannon(phist, qhist), dtype=float)
        if name == "fcss":
            bin_centres = (bins_arr[:-1] + bins_arr[1:]) / 2
            shape = (bin_centres.shape[0], *([1] * (phist.ndim - 1)))
            p_contrib = bin_centres.reshape(shape) * phist
            q_contrib = bin_centres.reshape(shape) * qhist
            p_fcontrib = p_contrib / np.sum(p_contrib, axis=0)
            q_fcontrib = q_contrib / np.sum(q_contrib, axis=0)
            return np.sum(np.abs(q_fcontrib - p_fcontrib), axis=0).astype(float)
        if name in ("lhd", "alhd"):
            return _axis0_lhd_metric(
                pfreq, qfreq, phist, qhist, min_freq, absolute=(name == "alhd")
            )
        return _axis0_wdh_metric(phist, qhist, bins_arr, pfreq.shape[1:])

    return {name: _metric(name) for name in typedistances}


def _calc_axis0_pdf_metrics(
    arr0: np.ndarray,
    arr1: np.ndarray,
    bins_arr: np.ndarray | None,
    typedistances: Sequence[str],
    min_freq: int,
) -> list[np.ndarray]:
    """
    Compute distribution metrics along axis 0, histogramming each array once.

    Parameters
    ----------
    arr0 : np.ndarray
        Target array with sample dimension at axis 0.
    arr1 : np.ndarray
        Prediction array with matching shape.
    bins_arr : np.ndarray | None
        Histogram bin edges (not needed if only ``'wd'`` is requested).
    typedistances : Sequence[str]
        Metric identifiers (``'pss'``, ``'jsd'``, ``'fcss'``, ``'lhd'``,
        ``'alhd'``, ``'wdh'``, or ``'wd'``).
    min_freq : int
        Sparse-bin frequency threshold for LHD/ALHD.

    Returns
    -------
    list[np.ndarray]
        One array of shape ``arr0.shape[1:]`` per entry of ``typedistances``.
    """
    binned = [name for name in typedistances if name != "wd"]
    scores: dict[str, np.ndarray] = {}
    if binned:
        assert bins_arr is not None
        scores = _axis0_metrics_from_counts(
            _axis0_counts(arr0, bins_arr),
            _axis0_counts(arr1, bins_arr),
            bins_arr,
            binned,
            min_freq,
        )
    if "wd" in typedistances:
        scores["wd"] = _axis0_wd_metric(arr0, arr1)
    return [scores[name] for name in typedistances]


# SPDX-FileCopyrightText: 2026 Klima consulting
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 2.
def calc_pdf_metric_nparray(
    arr0: np.ndarray,
    arr1: np.ndarray,
    axis: int | None = 0,
    bins_arr: np.ndarray | None = None,
    nbins: int = 100,
    bin_target_only: bool = True,
    typedistance: str = "pss",
    print_bins: bool = False,
    min_freq: int = 10,
    **kwargs: Any,
) -> np.ndarray | float:
    """
    Calculate distribution comparison metrics between two N-dimensional numpy arrays.

    Computes bin probabilities, then calculates the requested distance or similarity
    metric using the specified method.

    Copyright (c) 2026 Klima consulting
    License: MIT (see THIRD_PARTY_NOTICES.md)

    Parameters
    ----------
    arr0 : np.ndarray
        First N-dimensional array (Target).
    arr1 : np.ndarray
        Second N-dimensional array (must have same shape as arr0) (Prediction).
    axis : int or None, default 0
        None : compute over all axes.
        0 : compute over 0th axis so output has N-1 dimensions.
    bins_arr : np.ndarray or None, optional
        Explicitly define bins for histogram (default method, else use nbins).
    nbins : int, default 100
        Define bins using default hist method with nbins based on target arr0.
    bin_target_only : bool, default True
        True: for nbins option, base on target truth range only.
        False: for nbins option, base on truth and prediction range.
    typedistance : str, default 'pss'
        Define type of distance or score to compute ('pss', 'jsd', 'fcss', 'lhd', 'alhd', 'wdh', 'wd').
    print_bins : bool, default False
        True: Option to print info regarding number bins and edge values.
    min_freq : int, default 10
        Option for FCSS/LHD: filter out bins/frequencies <= min_freq.
    **kwargs : Any
        Supports legacy keyword alias ``printBins``.

    Returns
    -------
    np.ndarray or float
        Array of distribution comparison metrics or a single float.
    """
    if "printBins" in kwargs:
        print_bins = bool(kwargs.pop("printBins"))
    _raise_unexpected_kwargs(kwargs)

    _check_typedistances([typedistance])

    if axis not in (None, 0):
        raise ValueError(f"Error: axis not recognised as None or 0: {axis}")

    resolved_bins = _resolve_numpy_pdf_bins(
        arr0, arr1, bins_arr, nbins, bin_target_only
    )
    if print_bins:
        print(f"edges: {resolved_bins[0]}, {resolved_bins[1]},... {resolved_bins[-1]}")
        print(f"nbins: {len(resolved_bins) - 1}")

    if axis == 0 and len(arr0.shape) < 2:
        axis = None

    if axis is None:
        if typedistance == "wd":
            arr0_flat = arr0.reshape(np.prod(arr0.shape))
            arr1_flat = arr1.reshape(np.prod(arr1.shape))
            return _nan_wasserstein(arr0_flat, arr1_flat)
        pfreq, _ = np.histogram(arr0, bins=resolved_bins)
        qfreq, _ = np.histogram(arr1, bins=resolved_bins)
        return _pdf_metric_from_counts(
            pfreq, qfreq, resolved_bins, typedistance, min_freq
        )

    return _calc_axis0_pdf_metrics(arr0, arr1, resolved_bins, [typedistance], min_freq)[
        0
    ]


def _normalize_pdf_dims(
    pred_dims: list[Hashable],
    dim: str | tuple[str, ...] | None,
) -> tuple[str, ...]:
    """
    Normalize and validate the reduction dimensions ``dim`` against ``pred_dims``.

    Parameters
    ----------
    pred_dims : list[Hashable]
        Dimension names present on the prediction DataArray.
    dim : str | tuple[str, ...] | None
        Requested reduction dimensions (None reduces over all dimensions).

    Returns
    -------
    tuple[str, ...]
        Validated tuple of reduction dimension names.
    """
    if dim is None:
        dim_tuple = tuple(str(d) for d in pred_dims)
    elif isinstance(dim, str):
        dim_tuple = (dim,)
    else:
        dim_tuple = dim

    for dname in dim_tuple:
        if dname not in pred_dims:
            raise ValueError(
                f"Error; dim dimension '{dname}' not found in dims {pred_dims}. "
                f"Expected something like 'time', 'member', etc."
            )
    return dim_tuple


def _align_pdf_member_dim(
    target_xr: xr.DataArray,
    prediction_xr: xr.DataArray,
    member_name: str | None,
    emean: bool,
) -> tuple[xr.DataArray, xr.DataArray]:
    """
    Apply optional ensemble mean or broadcast target over ``member_name``.

    Parameters
    ----------
    target_xr : xr.DataArray
        Target DataArray.
    prediction_xr : xr.DataArray
        Prediction DataArray.
    member_name : str | None
        Ensemble member dimension name if present.
    emean : bool
        If True, average ``prediction_xr`` over ``member_name``.

    Returns
    -------
    tuple[xr.DataArray, xr.DataArray]
        Shape-aligned ``(target_xr, prediction_xr)`` DataArrays.
    """
    if (
        member_name is not None
        and member_name in prediction_xr.dims
        and member_name not in target_xr.dims
    ):
        if emean:
            prediction_xr = prediction_xr.mean(dim=member_name)
        else:
            target_xr = target_xr.expand_dims(
                {member_name: prediction_xr[member_name]}
            ).broadcast_like(prediction_xr)

    if target_xr.shape != prediction_xr.shape:
        raise ValueError(
            f"Error: Shape mismatch: Target ({target_xr.shape}), "
            f"Prediction ({prediction_xr.shape}). "
            f"Specify member_name if ensemble prediction."
        )
    return target_xr, prediction_xr


# SPDX-FileCopyrightText: 2026 Klima consulting
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 2.
def calc_pdf_metric_xr(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var: str,
    dim: str | tuple[str, ...] | None = None,
    index_fn: Callable[..., xr.Dataset | xr.DataArray] | None = None,
    season: str | None = None,
    member_name: str | None = None,
    emean: bool = False,
    bins_arr: np.ndarray | None = None,
    nbins: int = 100,
    typedistance: str = "pss",
    **kwargs: Any,
) -> xr.Dataset:
    """
    Compute distribution comparison metrics between two xarray Datasets.

    Filters by season, applies any index functions if specified, detects and handles
    ensemble member dimensions, and flattens along the specified dimensions before
    computing distribution comparison metrics.

    Copyright (c) 2026 Klima consulting
    License: MIT (see THIRD_PARTY_NOTICES.md)

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset.
    var : str
        Variable name to analyse.
    dim : str or tuple of str or None, optional
        Dimensions to compute distance over (e.g. ('time',)).
        None: compute distance over all data flattened.
    index_fn : Callable[..., xr.Dataset | xr.DataArray] or None, optional
        Optional function computing a desired index before metric calculations.
    season : str | None, optional
        Optional season or month standard name filter.
    member_name : str | None, optional
        Name of member dimension (ensemble prediction).
    emean : bool, default False
        Option to compute ensemble mean of prediction over member_name dimension.
    bins_arr : np.ndarray or None, optional
        Explicitly defined bins for histogram.
    nbins : int, default 100
        Number of bins for histogram.
    typedistance : str, default 'pss'
        Type of distance or score to compute ('pss', 'jsd', 'fcss', 'lhd', 'alhd', 'wdh', 'wd').
    **kwargs : Any
        Optional histogram settings (``bin_target_only: bool = True``,
        ``print_bins: bool = False`` / legacy ``printBins``, ``min_freq: int = 10``)
        and additional keyword arguments forwarded to ``index_fn``.

    Returns
    -------
    xr.Dataset
        Dataset of distribution comparison metrics.
    """
    return calc_pdf_metrics_xr(
        x0,
        x1,
        var,
        typedistances=(typedistance,),
        dim=dim,
        index_fn=index_fn,
        season=season,
        member_name=member_name,
        emean=emean,
        bins_arr=bins_arr,
        nbins=nbins,
        **kwargs,
    )[typedistance]


def _check_typedistances(typedistances: Sequence[str]) -> None:
    """Raise ``ValueError`` if any metric identifier is not supported."""
    for name in typedistances:
        if name not in _PDF_DISTANCES:
            raise ValueError(f"Error: typedistance not recognised: {name}")


def calc_pdf_metrics_xr(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var: str,
    typedistances: Sequence[str],
    dim: str | tuple[str, ...] | None = None,
    index_fn: Callable[..., xr.Dataset | xr.DataArray] | None = None,
    season: str | None = None,
    member_name: str | None = None,
    emean: bool = False,
    bins_arr: np.ndarray | None = None,
    nbins: int = 100,
    **kwargs: Any,
) -> dict[str, xr.Dataset]:
    """
    Compute several distribution metrics, histogramming the data only once.

    Same as calling :func:`calc_pdf_metric_xr` once per entry of
    ``typedistances``, but the bin edges and histograms are shared.

    Parameters
    ----------
    x0, x1 : xr.Dataset
        Ground truth and predicted datasets.
    var : str
        Variable name to analyse.
    typedistances : Sequence[str]
        Metrics to compute ('pss', 'jsd', 'fcss', 'lhd', 'alhd', 'wdh', 'wd').
    dim, index_fn, season, member_name, emean, bins_arr, nbins, **kwargs
        As in :func:`calc_pdf_metric_xr`.

    Returns
    -------
    dict[str, xr.Dataset]
        Metric dataset per entry of ``typedistances``.
    """
    call_extra = dict(kwargs)
    bin_target_only = bool(call_extra.pop("bin_target_only", True))
    print_bins = bool(call_extra.pop("print_bins", call_extra.pop("printBins", False)))
    min_freq = int(call_extra.pop("min_freq", 10))
    _check_typedistances(typedistances)

    target_xr = _get_pdf_input_da(x0, var, index_fn, season, call_extra)
    prediction_xr = _get_pdf_input_da(x1, var, index_fn, season, call_extra)

    dim_tuple = _normalize_pdf_dims(list(prediction_xr.dims), dim)
    target_xr, prediction_xr = _align_pdf_member_dim(
        target_xr, prediction_xr, member_name, emean
    )
    output_dims = [d for d in prediction_xr.dims if d not in dim_tuple]
    is_dask = target_xr.chunks is not None or prediction_xr.chunks is not None

    if not isinstance(bins_arr, np.ndarray):
        bins_arr = None
    if bins_arr is None and any(name != "wd" for name in typedistances):
        bins_arr = _pdf_bin_edges(
            target_xr, prediction_xr, None, nbins, bin_target_only
        )
    if print_bins and bins_arr is not None:
        print(f"edges: {bins_arr[0]}, {bins_arr[1]},... {bins_arr[-1]}")
        print(f"nbins: {len(bins_arr) - 1}")

    if not output_dims:
        return _flat_pdf_metrics(
            target_xr, prediction_xr, var, bins_arr, typedistances, min_freq
        )

    if is_dask:
        chunk_spec: dict[Hashable, Any] = {d: -1 for d in dim_tuple}
        chunk_spec.update({d: "auto" for d in output_dims})
        target_xr = target_xr.chunk(chunk_spec)
        prediction_xr = prediction_xr.chunk(chunk_spec)

    n_core = len(dim_tuple)

    def _block(a0: np.ndarray, a1: np.ndarray) -> np.ndarray:
        src = list(range(a0.ndim - n_core, a0.ndim))
        dst = list(range(n_core))
        a0 = np.moveaxis(a0, src, dst)
        a1 = np.moveaxis(a1, src, dst)
        out_shape = a0.shape[n_core:]
        n_total = int(np.prod(a0.shape[:n_core]))
        res = _calc_axis0_pdf_metrics(
            a0.reshape(n_total, *out_shape),
            a1.reshape(n_total, *out_shape),
            bins_arr,
            typedistances,
            min_freq,
        )
        return np.stack(res, axis=-1).astype(float)

    result = xr.apply_ufunc(
        _block,
        target_xr,
        prediction_xr,
        input_core_dims=[list(dim_tuple), list(dim_tuple)],
        output_core_dims=[["_metric"]],
        join="exact" if is_dask else "override",
        dask="parallelized",
        output_dtypes=[float],
        dask_gufunc_kwargs={"output_sizes": {"_metric": len(typedistances)}},
    ).transpose(*output_dims, "_metric")

    out = {}
    for i, name in enumerate(typedistances):
        ds = xr.Dataset({var: (output_dims, result.data[..., i])})
        _restore_output_coords(ds, prediction_xr, output_dims)
        out[name] = ds
    return out


def _pdf_bin_edges(
    target_xr: xr.DataArray,
    prediction_xr: xr.DataArray,
    bins_arr: np.ndarray | None,
    nbins: int,
    bin_target_only: bool,
) -> np.ndarray:
    """Bin edges for NumPy- or Dask-backed arrays (never gathers Dask data)."""
    if target_xr.chunks is None and prediction_xr.chunks is None:
        return _resolve_numpy_pdf_bins(
            target_xr.values, prediction_xr.values, bins_arr, nbins, bin_target_only
        )
    import dask.array as dsa

    return _compute_dask_bin_edges(
        dsa.asarray(target_xr.data),
        dsa.asarray(prediction_xr.data),
        bins_arr,
        nbins,
        bin_target_only,
    )


def _flat_counts(
    target_xr: xr.DataArray,
    prediction_xr: xr.DataArray,
    bins_arr: np.ndarray,
    keep: Sequence[Hashable] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bin counts over all dims but ``keep``, accumulated chunk by chunk for Dask data.

    Each result has the bins along axis 0, followed by the ``keep`` dims that
    the array has.
    """

    def _slices(da: xr.DataArray) -> tuple[tuple[int, ...], list[Any]]:
        dims = [d for d in keep if d in da.dims]
        shape = tuple(da.sizes[d] for d in dims)
        return shape, [da.isel(dict(zip(dims, i))).data for i in np.ndindex(shape)]

    parts = [_slices(da) for da in (target_xr, prediction_xr)]
    if target_xr.chunks is None and prediction_xr.chunks is None:
        counts = [[np.histogram(a, bins=bins_arr)[0] for a in p] for _, p in parts]
    else:
        import dask
        import dask.array as dsa

        lazy = [
            [dsa.histogram(dsa.asarray(a), bins=bins_arr)[0] for a in p]
            for _, p in parts
        ]
        counts = list(dask.compute(*lazy))
    pfreq, qfreq = (
        np.stack(c, axis=-1).reshape(-1, *shape) for c, (shape, _) in zip(counts, parts)
    )
    return pfreq, qfreq


def _flat_pdf_metrics(
    target_xr: xr.DataArray,
    prediction_xr: xr.DataArray,
    var: str,
    bins_arr: np.ndarray | None,
    typedistances: Sequence[str],
    min_freq: int,
) -> dict[str, xr.Dataset]:
    """
    Scalar distribution metrics over all dims of two arrays.

    Only 'wd' (exact Wasserstein over all values) needs the full data in
    memory; the others come from one pair of histograms.
    """
    out: dict[str, xr.Dataset] = {}
    counts: tuple[np.ndarray, np.ndarray] | None = None
    for name in typedistances:
        if name == "wd":
            if target_xr.chunks is not None or prediction_xr.chunks is not None:
                warnings.warn(
                    "typedistance='wd' over all dims needs all data in memory; "
                    "use 'wdh' for large dask-backed datasets.",
                    stacklevel=4,
                )
            dist = _nan_wasserstein(
                target_xr.values.ravel(), prediction_xr.values.ravel()
            )
        else:
            assert bins_arr is not None
            if counts is None:
                counts = _flat_counts(target_xr, prediction_xr, bins_arr)
            dist = _pdf_metric_from_counts(*counts, bins_arr, name, min_freq)
        out[name] = xr.Dataset({var: dist})
    return out


def calc_histdata_xr(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var: str,
    index_fn: Callable[..., xr.Dataset | xr.DataArray] | None = None,
    season: str | None = None,
    bins_arr: np.ndarray | None = None,
    nbins: int = 100,
    bin_target_only: bool = True,
    **index_kwargs: Any,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    """
    Compute histogram for two xarray Datasets.

    Filters by season, applies any index functions if specified, and
    flattens across time, lat, lon.

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset.
    var : str
        Variable name to analyse.
    index_fn : Callable[..., xr.Dataset | xr.DataArray] or None, optional
        Optional function computing a desired index before metric calculations.
    season : str | None, optional
        Optional season or month standard name filter.
    bins_arr : np.ndarray or None, optional
        Explicitly defined bins for histogram.
    nbins : int, default 100
        Number of bins for histogram.
    bin_target_only : bool, default True
        True: base nbins range on target truth range only.
        False: base range on truth and prediction range combined.
    **index_kwargs : Any
        Additional keyword arguments passed to the index function.

    Returns
    -------
    xr.Dataset, xr.Dataset, xr.Dataset
        Datasets of histogram output.
    """
    target_xr = _get_pdf_input_da(x0, var, index_fn, season, index_kwargs)
    prediction_xr = _get_pdf_input_da(x1, var, index_fn, season, index_kwargs)

    edges = _pdf_bin_edges(target_xr, prediction_xr, bins_arr, nbins, bin_target_only)
    pfreq, qfreq = _flat_counts(target_xr, prediction_xr, edges)
    return _histdata_from_counts(pfreq, qfreq, edges, var)


def _histdata_from_counts(
    pfreq: np.ndarray, qfreq: np.ndarray, edges: np.ndarray, var: str
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    """Density histograms and bin edges, NaN-padded to the edges' length."""
    db = np.array(np.diff(edges), float)
    # Same as np.histogram density=True
    phist = pfreq / db / pfreq.sum()
    qhist = qfreq / db / qfreq.sum()
    phist_ds = xr.Dataset({var: ("bins", np.append(phist, np.nan))})
    qhist_ds = xr.Dataset({var: ("bins", np.append(qhist, np.nan))})
    edge_ds = xr.Dataset({var: ("bins", edges)})
    return phist_ds, qhist_ds, edge_ds


def calc_flat_pdf_xr(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var: str,
    typedistances: Sequence[str],
    dim: str | tuple[str, ...] | None = None,
    season: str | None = None,
    member_name: str | None = None,
    nbins: int = 100,
    bin_target_only: bool = True,
    min_freq: int = 10,
) -> tuple[dict[str, xr.Dataset], tuple[xr.Dataset, xr.Dataset, xr.Dataset]]:
    """
    Histogram two datasets once, and score them from the counts.

    Same results as :func:`calc_histdata_xr` plus one
    :func:`calc_pdf_metric_xr` call per metric, for one pass over the data.
    Meant for ``dim`` covering time and space: each dim left out (e.g. the
    members of ``x1``) is scored separately, while the returned histograms
    always pool all dims.

    Parameters
    ----------
    x0, x1 : xr.Dataset
        Ground truth and predicted datasets.
    var : str
        Variable name to analyse.
    typedistances : Sequence[str]
        Histogram-based metrics to compute (all but 'wd').
    dim : str or tuple of str or None, optional
        Dimensions to score over. None: all of them.
    season : str | None, optional
        Optional season or month standard name filter.
    member_name : str | None, optional
        Name of member dimension (ensemble prediction).
    nbins : int, default 100
        Number of bins for histogram.
    bin_target_only : bool, default True
        True: base nbins range on target truth range only.
        False: base range on truth and prediction range combined.
    min_freq : int, default 10
        LHD/ALHD ignore bins with counts <= min_freq.

    Returns
    -------
    tuple
        ``(metrics, (target_hist, prediction_hist, bin_edges))``.
    """
    _check_typedistances(typedistances)
    if "wd" in typedistances:
        raise ValueError("Error: 'wd' cannot be computed from a histogram")

    target_xr = filter_by_monthseason(x0, season)[var]
    prediction_xr = filter_by_monthseason(x1, season)[var]
    dim_tuple = _normalize_pdf_dims(list(prediction_xr.dims), dim)
    keep = [d for d in prediction_xr.dims if d not in dim_tuple]
    # Checks the shapes; the target itself is counted before broadcasting
    paired_xr, _ = _align_pdf_member_dim(target_xr, prediction_xr, member_name, False)

    edges = _pdf_bin_edges(target_xr, prediction_xr, None, nbins, bin_target_only)
    pfreq, qfreq = _flat_counts(target_xr, prediction_xr, edges, keep)
    hist = _histdata_from_counts(
        pfreq.reshape(len(edges) - 1, -1).sum(axis=1),
        qfreq.reshape(len(edges) - 1, -1).sum(axis=1),
        edges,
        var,
    )

    # The target is paired with every member: its counts are shared by the
    # per-member scores, or repeated if the members are pooled in one score
    n_rep = paired_xr.size // target_xr.size
    if pfreq.shape != qfreq.shape:
        n_rep //= qfreq[0].size
        pfreq = np.broadcast_to(pfreq.reshape(-1, *([1] * len(keep))), qfreq.shape)
    pfreq = pfreq * n_rep

    if not keep:
        metrics = {
            name: xr.Dataset(
                {var: _pdf_metric_from_counts(pfreq, qfreq, edges, name, min_freq)}
            )
            for name in typedistances
        }
        return metrics, hist

    metrics = {}
    scores = _axis0_metrics_from_counts(pfreq, qfreq, edges, typedistances, min_freq)
    for name, values in scores.items():
        metrics[name] = xr.Dataset({var: (keep, values)})
        _restore_output_coords(metrics[name], prediction_xr, keep)
    return metrics, hist


def _half_ensemble_spread(ens: np.ndarray, fair_est: bool) -> np.ndarray:
    """
    Compute 1/2 * E|X - X'| over the last (member) axis, ignoring NaN members.

    Uses the order-statistics identity
    sum_ij |x_i - x_j| = 2 * sum_i (2i - m - 1) * x_(i),
    with x_(i) the i-th smallest of the m valid members. This needs O(M) memory,
    against O(M^2) for the explicit pairwise differences.

    Parameters
    ----------
    ens : np.ndarray
        Ensemble values, with members along the last axis.
    fair_est : bool
        True normalises by the m * (m - 1) pairs with i != j, False by all m^2.

    Returns
    -------
    np.ndarray
        Half spread, with the member axis removed. Zero where only one member
        is valid, NaN where none is.
    """
    m = np.count_nonzero(~np.isnan(ens), axis=-1)
    rank = np.arange(1, ens.shape[-1] + 1)
    # np.sort places NaN last, so the first m entries are the valid members.
    # The integer weights promote to float64, limiting cancellation error.
    total = np.nansum(
        (2 * rank - m[..., np.newaxis] - 1) * np.sort(ens, axis=-1), axis=-1
    )
    npairs = m * (m - 1) if fair_est else m * m
    half_spread = np.where(m > 0, total / np.maximum(npairs, 1), np.nan)
    return half_spread.astype(np.result_type(ens.dtype, np.float32), copy=False)


def crps_xr(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var: str,
    dim: str | tuple[str, ...] | None = None,
    season: str | None = None,
    fair_est: bool = True,
) -> xr.Dataset:
    """
    Compute the crps for two xarray Datasets,
    using the form:
    CRPS(X, y) = E|X - y| - 1/2 * E|X - X'|

    NaN members are ignored point by point: both terms, and the fair spread
    adjustment, use the number of valid members at each point.

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset.
    var : str
        Variable name to analyse.
    dim : str or tuple of str or None, optional
        Dimension(s) along which to aggregate over.
        None -> output has same dimensions as x0
        Note, subsequent averages should define dim order for
        floating point accuracy wrt crps_xr with dim ne None,
        e.g. crps.mean(dim=("time", "lat", "lon"))
    season : str | None, optional
        Season to filter before computing the PSD.
    fair_est : bool
        True includes option to adjust to fair spread estimate,
        i.e. ignores pairs i=j on diagonal. The spread is zero where fewer
        than two members are valid.

    Returns
    -------
    xr.Dataset
        crps.

    Raises
    ------
    ValueError
        If can't determine member dimension
    """
    # Spot member dimension name if exists
    member_dim: str | None = None
    x0_dims = set(x0.dims)
    x1_dims = set(x1.dims)
    extra_dim = x1_dims - x0_dims
    if len(extra_dim) > 1:
        raise ValueError(_ERR_EXTRA_DIMS)
    if len(extra_dim) == 1:
        member_dim = str(list(extra_dim)[0])
    if member_dim is None:
        raise ValueError(
            "Error: can't compute CRPS if can't determine member dimension"
        )

    x0_filtered = filter_by_monthseason(x0, season)
    x1_filtered = filter_by_monthseason(x1, season)

    x0_da = x0_filtered[var]
    x1_da = x1_filtered[var]

    if x1_da.chunks is not None:
        # The spread needs all members in one chunk; "auto" on the other dims
        # stops chunks growing by a factor of the ensemble size.
        x1_da = x1_da.chunk(
            {d: (-1 if d == member_dim else "auto") for d in x1_da.dims}
        )

    # Accuracy
    accuracy = abs(x1_da - x0_da).mean(member_dim)
    # Spread
    half_spread = xr.apply_ufunc(
        _half_ensemble_spread,
        x1_da,
        kwargs={"fair_est": fair_est},
        input_core_dims=[[member_dim]],
        dask="parallelized",
        output_dtypes=[np.result_type(x1_da.dtype, np.float32)],
    )

    crps_da = accuracy - half_spread

    if dim is not None:
        crps_da = crps_da.mean(dim=dim)

    crps_ds = xr.Dataset({var: crps_da})

    return crps_ds


def data_to_binary(
    x: xr.Dataset,
    var: str,
    threshold: xr.Dataset | xr.DataArray | int | float,
    relation: str = "gt",
) -> xr.Dataset:
    ops = {
        "ge": lambda a, t: a >= t,
        "gt": lambda a, t: a > t,
        "le": lambda a, t: a <= t,
        "lt": lambda a, t: a < t,
    }
    if relation not in ops:
        raise ValueError(f"relation must be one of {list(ops)}, got {relation!r}")

    threshold_new: xr.DataArray | int | float
    if isinstance(threshold, (int, float)):
        threshold_new = threshold
    elif isinstance(threshold, (xr.Dataset, xr.DataArray)):
        # Pull out the matching variable var so work with a DataArray
        thresh_da = threshold[var] if isinstance(threshold, xr.Dataset) else threshold

        sdims = spatial_dims(x, var)
        if any(x.sizes[d] != thresh_da.sizes.get(d) for d in sdims):
            raise ValueError(
                f"Spatial shape mismatch: input "
                f"({', '.join(str(x.sizes[d]) for d in sdims)}) "
                f"!= threshold "
                f"({', '.join(str(thresh_da.sizes.get(d)) for d in sdims)}) "
                f"on dims {sdims}"
            )

        dims_thresh = set(thresh_da.dims)
        other_dims_thresh = dims_thresh - set(sdims)
        if not other_dims_thresh:
            threshold_new = thresh_da
        else:
            # Broadcast the threshold back onto actual time axis via dayofyear
            doy = threshold_dayofyear(x["time"], thresh_da)
            threshold_new = thresh_da.sel(dayofyear=doy)
    else:
        threshold_new = threshold

    x_binary = xr.Dataset({var: ops[relation](x[var], threshold_new).astype(float)})
    return x_binary


def bs_xr(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var: str,
    threshold: xr.Dataset | int | float,
    relation: str = "gt",
    dim: str | tuple[str, ...] | None = None,
    season: str | None = None,
    fair_est: bool = True,
) -> xr.Dataset:
    """
    Compute the Brier Score (BS) for two xarray Datasets by first
    converting truth and prediction datasets to a binary event fields
    (relative to threshold) and then calling `crps_xr` on these
    binary fields, as CRPS == Brier Score for probabilistic
    forecasts (p in [0, 1]) of a binary event (y in {0, 1}):

        E|X - y| - 1/2*E|X - X'| == (p - y)^2

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset.
    var : str
        Variable name to analyse.
    threshold : xr.Dataset | int | float
        Threshold used to define the binary event.
    relation : str, default 'gt'
        Relationship of event to threshold: 'gt', 'ge', 'lt', 'le'.
    dim : str or tuple of str or None, optional
        Dimension(s) along which to aggregate over.
        None -> output has same dimensions as x0 (as crps_xr).
    season : str | None, optional
        Season to filter before computing the BS.
    fair_est : bool
        True adjusts to the fair (unbiased for finite ensemble size)
        estimator, ignoring pairs i=j on the diagonal. Passed through
        to crps_xr.

    Returns
    -------
    xr.Dataset
        Brier Score (bs).

    Raises
    ------
    ValueError
        If comparison is invalid, or crps_xr can't determine the
        member dimension.
    """

    x0_filtered = filter_by_monthseason(x0, season)
    x1_filtered = filter_by_monthseason(x1, season)

    # Convert both fields to binary (0/1) event indicators, preserving
    # all dims/coords (including the member dim on x1).
    x0_binary = data_to_binary(x0_filtered, var, threshold, relation)
    x1_binary = data_to_binary(x1_filtered, var, threshold, relation)

    # CRPS of binary fields == (fair) Brier Score.
    bs_ds = crps_xr(
        x0_binary, x1_binary, var, dim=dim, season=season, fair_est=fair_est
    )

    return bs_ds


def mean_spread_skill_ratio(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var: str,
    dim: str | tuple[str, ...] | None = None,
    season: str | None = None,
) -> xr.Dataset:
    """
    Compute the spread skill ratio for an ensemble prediction.
    For ensembles with at least 2 members.

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset.
    var : str
        Variable name to analyse.
    dim : str or tuple of str or None, optional
        Dimension(s) along which to aggregate over.
    season : str | None, optional
        Season to filter before computing the index.

    Returns
    -------
    xr.Dataset or xr.DataArray
        spread skill ratio
        e.g. dim=['time'] -> output dims ['lat','lon']
        ~1 = well calibrated
        >1 => over-dispersive
        <1 => under-dispersive
        NaN where the RMSE of the ensemble mean is < 1e-12 (undefined)

    Raises
    ------
    ValueError
        If can't determine member dimension
    """
    # Spot member dimension name if exists
    member_dim: str | None = None
    x0_dims = set(x0.dims)
    x1_dims = set(x1.dims)
    extra_dim = x1_dims - x0_dims
    if len(extra_dim) > 1:
        raise ValueError(_ERR_EXTRA_DIMS)
    if len(extra_dim) == 1:
        member_dim = str(list(extra_dim)[0])

    if member_dim is None:
        raise ValueError("Error: can't compute ensemble spread if no member dimension")

    nmem = x1.sizes[member_dim]
    if nmem < 2:
        raise ValueError("Error: can't compute ensemble spread if < 2 members")

    x0_filtered = filter_by_monthseason(x0, season)
    x1_filtered = filter_by_monthseason(x1, season)

    x0_da = x0_filtered[var]
    x1_da = x1_filtered[var]

    # Ensemble mean and spread with correction for small samples
    ens_mean = x1_da.mean(member_dim)
    ens_var = x1_da.var(member_dim, ddof=0) * (nmem + 1) / (nmem - 1)

    # Error of ensemble mean vs target
    error = ens_mean - x0_da
    sq_error = error**2

    rmserror = np.sqrt(sq_error.mean(dim=dim))
    mean_spread = np.sqrt(ens_var.mean(dim=dim))

    # Mask where the ensemble-mean error is ~0: the ratio is undefined there
    spread_skill_ratio = (mean_spread / rmserror).where(rmserror >= _DIV_EPS)

    spread_skill_ratio_ds = xr.Dataset({var: spread_skill_ratio})

    return spread_skill_ratio_ds


def _whole_field_chunks(da, leading_dims, lat_name, lon_name, block_mib=32):
    """
    Dask chunks holding whole (lat, lon) fields, about ``block_mib`` MiB of
    float64 each: the longest leading dim is split into blocks of whole fields,
    the other leading dims into single fields.

    Small blocks keep per-task memory low for per-field scores (FSS, SAL),
    whose working copies are several times the size of the input block.
    """
    field_bytes = da.sizes[lat_name] * da.sizes[lon_name] * 8
    n_fields = max(1, int(block_mib * 2**20 // field_bytes))
    chunks = {lat_name: -1, lon_name: -1}
    if leading_dims:
        longest = max(leading_dims, key=lambda d: da.sizes[d])
        chunks |= {d: 1 for d in leading_dims} | {longest: n_fields}
    return chunks


# Outputs of compute_sal, in the order compute_sal_xr returns them
_SAL_FIELDS = (
    ("sal_s", np.float64),
    ("sal_a", np.float64),
    ("sal_l", np.float64),
    ("sal_l1", np.float64),
    ("sal_l2", np.float64),
    ("sal_targ_num", np.int64),
    ("sal_pred_num", np.int64),
)


def _sal_fields(prediction, target, **sal_kwargs):
    """
    SAL of each 2-D field in numpy arrays shaped [..., lat, lon].

    Core of :func:`compute_sal_xr`, applied blockwise. Returns one array of
    the leading shape [...] per entry of ``_SAL_FIELDS``.
    """
    leading_shape = prediction.shape[:-2]
    n_total = int(np.prod(leading_shape))
    prediction_flat = prediction.reshape(n_total, *prediction.shape[-2:])
    target_flat = target.reshape(n_total, *target.shape[-2:])

    out = {name: np.empty(n_total, dtype=dtype) for name, dtype in _SAL_FIELDS}
    for i in range(n_total):
        sal_tmp, _, _ = compute_sal(prediction_flat[i], target_flat[i], **sal_kwargs)
        for name, _ in _SAL_FIELDS:
            out[name][i] = sal_tmp[name].item()

    return tuple(out[name].reshape(leading_shape) for name, _ in _SAL_FIELDS)


def _align_spatial_field_pair(
    prediction_xr: xr.DataArray,
    target_xr: xr.DataArray,
    lat_name: str,
    lon_name: str,
    member_name: str | None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """
    Validate spatial dims, broadcast member dim, transpose, and chunk a field pair.

    Parameters
    ----------
    prediction_xr : xr.DataArray
        Prediction DataArray with horizontal dims ``lat_name`` and ``lon_name``.
    target_xr : xr.DataArray
        Target DataArray with matching horizontal dims.
    lat_name : str
        Latitude/vertical spatial dimension name.
    lon_name : str
        Longitude/horizontal spatial dimension name.
    member_name : str | None
        Optional ensemble member dimension name.

    Returns
    -------
    tuple[xr.DataArray, xr.DataArray]
        Aligned, transposed, and chunk-prepared ``(prediction_xr, target_xr)``.
    """
    for name, xr_obj in (
        (lat_name, target_xr),
        (lon_name, target_xr),
        (lat_name, prediction_xr),
        (lon_name, prediction_xr),
    ):
        if name not in xr_obj.dims:
            raise ValueError(
                f"Spatial dimension '{name}' not found in dims {list(xr_obj.dims)}. "
                f"Use lat_name/lon_name to specify the correct dimension names."
            )

    if (
        member_name is not None
        and member_name in prediction_xr.dims
        and member_name not in target_xr.dims
    ):
        target_xr = target_xr.expand_dims(
            {member_name: prediction_xr[member_name]}
        ).broadcast_like(prediction_xr)

    target_xr = target_xr.transpose(..., *prediction_xr.dims, missing_dims="ignore")
    if target_xr.shape != prediction_xr.shape:
        raise ValueError(
            f"Shape mismatch: Target ({target_xr.shape}), "
            f"Prediction ({prediction_xr.shape})"
        )

    spatial_dim_set = {lat_name, lon_name}
    leading_dims = [d for d in prediction_xr.dims if d not in spatial_dim_set]
    ordered_dims = [*leading_dims, lat_name, lon_name]
    prediction_xr = prediction_xr.transpose(*ordered_dims)
    target_xr = target_xr.transpose(*ordered_dims)

    if prediction_xr.chunks is not None or target_xr.chunks is not None:
        chunks = _whole_field_chunks(prediction_xr, leading_dims, lat_name, lon_name)
        prediction_xr = prediction_xr.chunk(chunks)
        target_xr = target_xr.chunk(chunks)

    return prediction_xr, target_xr


# SPDX-FileCopyrightText: 2026 Klima consulting
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 2.
def compute_sal_xr(
    prediction_xr: xr.DataArray,
    target_xr: xr.DataArray,
    var: str,
    e_thresh_fix: float | None = None,
    e_thresh_pr_fix: float | None = None,
    thr_quantile: float | None = None,
    thr_factor: float | None = None,
    min_fac: float | str | None = None,
    minsize: int = 0,
    structure: np.ndarray = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int),
    lat_name: str = "lat",
    lon_name: str = "lon",
    **kwargs: Any,
) -> tuple[xr.Dataset, ...]:
    """
    Compute SAL score wrt given threshold(s) over xarray DataArrays.

    Based on Wernli et al., 2008 and 2009. Assumes input fields are non-negative
    (like precipitation).

    Copyright (c) 2026 Klima consulting
    License: MIT (see THIRD_PARTY_NOTICES.md)

    Parameters
    ----------
    prediction_xr : xr.DataArray
        Prediction field data containing ``lat_name`` and ``lon_name``.
    target_xr : xr.DataArray
        Target field data with matching spatial shape.
    var : str
        Variable name to analyse.
    e_thresh_fix : float | None, optional
        Fixed threshold for target events (legacy alias ``eThreshFix``).
    e_thresh_pr_fix : float | None, optional
        Fixed threshold for prediction events (legacy alias ``eThreshPrFix``).
    thr_quantile : float | None, optional
        Quantile in ``[0.0, 1.0]`` used when fixed thresholds are omitted.
    thr_factor : float | None, optional
        Multiplicative factor applied to the quantile threshold.
    min_fac : float | str | None, optional
        Optional lower mask before quantile computation (legacy alias ``minFac``).
    minsize : int, default 0
        Minimum object size in grid points.
    structure : np.ndarray, optional
        3x3 connectivity structure passed to ``scipy.ndimage.label``.
    lat_name : str, default 'lat'
        Name of the latitude/vertical dimension.
    lon_name : str, default 'lon'
        Name of the longitude/horizontal dimension.
    **kwargs : Any
        Supports optional ``member_name`` (``str | None``, default ``None``)
        and legacy keyword aliases ``eThreshFix``, ``eThreshPrFix``,
        and ``minFac``.

    Returns
    -------
    tuple[xr.Dataset, ...]
        Seven Datasets corresponding to ``_SAL_FIELDS``.
    """
    member_name: str | None = kwargs.pop("member_name", None)
    if "eThreshFix" in kwargs:
        e_thresh_fix = kwargs.pop("eThreshFix")
    if "eThreshPrFix" in kwargs:
        e_thresh_pr_fix = kwargs.pop("eThreshPrFix")
    if "minFac" in kwargs:
        min_fac = kwargs.pop("minFac")
    _raise_unexpected_kwargs(kwargs)

    prediction_xr, target_xr = _align_spatial_field_pair(
        prediction_xr, target_xr, lat_name, lon_name, member_name
    )

    if bool(target_xr.min(skipna=True) < 0) or bool(prediction_xr.min(skipna=True) < 0):
        print("WARNING: input fields contain negative values. SAL score function ")
        print("assumes non-negative values, so may behave unexpectedly.")

    spatial_core = [lat_name, lon_name]
    sal_das = xr.apply_ufunc(
        _sal_fields,
        prediction_xr,
        target_xr,
        input_core_dims=[spatial_core, spatial_core],
        output_core_dims=[[]] * len(_SAL_FIELDS),
        kwargs=dict(
            e_thresh_fix=e_thresh_fix,
            e_thresh_pr_fix=e_thresh_pr_fix,
            thr_factor=thr_factor,
            thr_quantile=thr_quantile,
            min_fac=min_fac,
            minsize=minsize,
            structure=structure,
        ),
        dask="parallelized",
        output_dtypes=[dtype for _, dtype in _SAL_FIELDS],
    )

    # (structure, amplitude, location, location_1, location_2,
    #  targ_num, pred_num), each with the leading dims and their coords
    sal_all = tuple(xr.Dataset({var: da}) for da in sal_das)

    return sal_all


def _object_sizes(labeled_array, num_features):
    """Number of grid points in each object 1..num_features, as floats."""
    counts = np.bincount(labeled_array.ravel(), minlength=num_features + 1)
    return counts[1 : num_features + 1].astype(float)


def _drop_small_objects(labeled_array, sizes, minsize):
    """
    Remove objects smaller than minsize and renumber the rest 1..n, keeping
    their order. Returns the new labelled array and number of objects.
    """
    keep = sizes >= minsize
    new_labels = np.zeros(len(sizes) + 1, dtype=labeled_array.dtype)
    new_labels[1:][keep] = np.arange(1, keep.sum() + 1)
    return new_labels[labeled_array], int(keep.sum())


def _object_maxima(field, labeled_array, num_features):
    """Max value in each object 1..num_features (no sort, unlike ndimage)."""
    in_object = labeled_array > 0
    maxima = np.full(num_features + 1, -np.inf)
    np.maximum.at(maxima, labeled_array[in_object], field[in_object])
    return maxima[1:]


def _object_centres_of_mass(weights, labeled_array, index):
    """Centre of mass (row, col) of each labelled object, shape [n, 2]."""
    com = sp.ndimage.center_of_mass(weights, labeled_array, index)
    return np.asarray(com, dtype=float).reshape(len(index), 2)


def _nanquantile_or_nan(values, q):
    """``np.nanquantile`` that returns NaN, without warning, if no finite values."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan
    return np.quantile(finite, q)


def _nanmin_or_nan(values):
    """``np.nanmin`` that returns NaN, without warning, if no finite values."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan
    return finite.min()


def _nanmax_or_nan(values):
    """``np.nanmax`` that returns NaN, without warning, if no finite values."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan
    return finite.max()


def _resolve_sal_thresholds(
    target: np.ndarray,
    prediction: np.ndarray,
    e_thresh_fix: float | None,
    e_thresh_pr_fix: float | None,
    thr_quantile: float | None,
    thr_factor: float | None,
    min_fac: float | str | None,
) -> tuple[float, float]:
    """
    Resolve target and prediction event thresholds for SAL object detection.

    Parameters
    ----------
    target : np.ndarray
        Two-dimensional target field.
    prediction : np.ndarray
        Two-dimensional prediction field.
    e_thresh_fix : float | None
        Optional fixed threshold for target.
    e_thresh_pr_fix : float | None
        Optional fixed threshold for prediction (defaults to ``e_thresh_fix``).
    thr_quantile : float | None
        Quantile value used when fixed thresholds are omitted (default ``0.95``).
    thr_factor : float | None
        Scale factor applied to quantile threshold (default ``1/15``).
    min_fac : float | str | None
        Optional lower value mask before computing quantiles.

    Returns
    -------
    tuple[float, float]
        Event thresholds ``(e_thresh, e_thresh_pr)``.
    """
    if e_thresh_fix is not None:
        return e_thresh_fix, (
            e_thresh_fix if e_thresh_pr_fix is None else e_thresh_pr_fix
        )

    q = 0.95 if thr_quantile is None else thr_quantile
    factor = (1 / 15.0) if thr_factor is None else thr_factor

    if min_fac is not None and not isinstance(min_fac, (numbers.Real, str)):
        raise TypeError(
            f"minFac must be a real number, a string or None, not "
            f"{type(min_fac).__name__}"
        )
    if isinstance(min_fac, numbers.Real):  # includes NumPy scalars
        return (
            factor * _nanquantile_or_nan(target[target > min_fac], q),
            factor * _nanquantile_or_nan(prediction[prediction > min_fac], q),
        )
    if min_fac == "min":
        return (
            factor * _nanquantile_or_nan(target[target > _nanmin_or_nan(target)], q),
            factor
            * _nanquantile_or_nan(
                prediction[prediction > _nanmin_or_nan(prediction)], q
            ),
        )
    return (
        factor * _nanquantile_or_nan(target, q),
        factor * _nanquantile_or_nan(prediction, q),
    )


def _label_sal_field_objects(
    field: np.ndarray,
    threshold: float,
    minsize: int,
    structure: np.ndarray,
) -> tuple[np.ndarray, int, np.ndarray] | None:
    """
    Label connected exceedance objects in a 2D field and filter by ``minsize``.

    Parameters
    ----------
    field : np.ndarray
        Two-dimensional numeric field.
    threshold : float
        Exceedance threshold defining object pixels.
    minsize : int
        Minimum object size in grid cells.
    structure : np.ndarray
        Connectivity kernel passed to ``scipy.ndimage.label``.

    Returns
    -------
    tuple[np.ndarray, int, np.ndarray] | None
        ``(labeled_array, num_features, sizes)`` when at least one qualifying
        object exists, otherwise ``None``.
    """
    masked: np.ndarray = (field > threshold) & np.isfinite(field)
    labeled_array, num_features = sp.ndimage.label(masked, structure=structure)
    if num_features == 0:
        return None
    sizes = _object_sizes(labeled_array, num_features)
    if sizes.max() < minsize:
        return None
    if minsize > 1 and sizes.min() < minsize:
        labeled_array, num_features = _drop_small_objects(labeled_array, sizes, minsize)
        sizes = _object_sizes(labeled_array, num_features)
    return labeled_array, num_features, sizes


def _build_sal_object_dataset(
    obj_com: np.ndarray,
    obj_max: np.ndarray,
    obj_size: np.ndarray,
    labeled_array: np.ndarray,
) -> xr.Dataset:
    """
    Package per-object SAL diagnostics into an ``xr.Dataset``.

    Parameters
    ----------
    obj_com : np.ndarray
        Array of object centers of mass shaped ``(n_objects, 2)``.
    obj_max : np.ndarray
        Maximum field value per object.
    obj_size : np.ndarray
        Grid-cell count per object.
    labeled_array : np.ndarray
        Two-dimensional integer label mask.

    Returns
    -------
    xr.Dataset
        Dataset with per-object statistics and labeled array.
    """
    return xr.Dataset(
        {
            "obj_com_lat": ("object_num", obj_com[:, 0]),
            "obj_com_lon": ("object_num", obj_com[:, 1]),
            "obj_max": ("object_num", obj_max),
            "obj_size": ("object_num", obj_size),
            "obj_labeled_array": (["lat", "lon"], labeled_array),
        }
    )


# SPDX-FileCopyrightText: 2026 Klima consulting
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 2.
def compute_sal(
    prediction: np.ndarray,
    target: np.ndarray,
    e_thresh_fix: float | None = None,
    e_thresh_pr_fix: float | None = None,
    thr_quantile: float | None = None,
    thr_factor: float | None = None,
    min_fac: float | str | None = None,
    minsize: int = 0,
    structure: np.ndarray = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int),
    print_thresh: bool = False,
    **kwargs: Any,
) -> tuple[xr.Dataset, xr.Dataset | None, xr.Dataset | None]:
    """
    Compute SAL score wrt given threshold(s) for a 2D target/prediction pair.

    Based on Wernli et al., 2008 and 2009. Assumes input fields are non-negative.

    Copyright (c) 2026 Klima consulting
    License: MIT (see THIRD_PARTY_NOTICES.md)

    Parameters
    ----------
    prediction : np.ndarray
        Prediction field data as 2D ``[lat, lon]`` array.
    target : np.ndarray
        Target field data with same shape as ``prediction``.
    e_thresh_fix : float | None, optional
        Fixed threshold for target events (legacy alias ``eThreshFix``).
    e_thresh_pr_fix : float | None, optional
        Fixed threshold for prediction events (legacy alias ``eThreshPrFix``).
    thr_quantile : float | None, optional
        Quantile value in ``[0.0, 1.0]`` when fixed thresholds are omitted.
    thr_factor : float | None, optional
        Scale factor applied to quantile threshold.
    min_fac : float | str | None, optional
        Optional lower mask before quantile computation (legacy alias ``minFac``).
    minsize : int, default 0
        Minimum object size in grid points.
    structure : np.ndarray, optional
        3x3 connectivity array for ``scipy.ndimage.label``.
    print_thresh : bool, default False
        If True, print resolved thresholds (legacy alias ``printThresh``).
    **kwargs : Any
        Supports legacy keyword aliases ``eThreshFix``, ``eThreshPrFix``,
        ``minFac``, and ``printThresh``.

    Returns
    -------
    tuple[xr.Dataset, xr.Dataset | None, xr.Dataset | None]
        SAL summary Dataset and optional target/prediction object Datasets.
    """
    if "eThreshFix" in kwargs:
        e_thresh_fix = kwargs.pop("eThreshFix")
    if "eThreshPrFix" in kwargs:
        e_thresh_pr_fix = kwargs.pop("eThreshPrFix")
    if "minFac" in kwargs:
        min_fac = kwargs.pop("minFac")
    if "printThresh" in kwargs:
        print_thresh = bool(kwargs.pop("printThresh"))
    _raise_unexpected_kwargs(kwargs)

    if target.shape != prediction.shape:
        raise ValueError(
            f"Shape mismatch: target ({target.shape}, prediction {prediction.shape})"
        )

    minsize_int = 0 if minsize is None else int(minsize)
    e_thresh, e_thresh_pr = _resolve_sal_thresholds(
        target,
        prediction,
        e_thresh_fix,
        e_thresh_pr_fix,
        thr_quantile,
        thr_factor,
        min_fac,
    )
    if print_thresh:
        print(f"eThresh={e_thresh:.3f}")
        print(f"eThreshPr={e_thresh_pr:.3f}")

    no_object_xr = xr.Dataset(
        {
            "sal_s": np.nan,
            "sal_a": np.nan,
            "sal_l": np.nan,
            "sal_l1": np.nan,
            "sal_l2": np.nan,
            "sal_targ_num": 0,
            "sal_pred_num": 0,
        }
    )

    if _nanmax_or_nan(target) <= e_thresh or _nanmax_or_nan(prediction) <= e_thresh_pr:
        print("No Objects Found: Event thresholds too large")
        return no_object_xr, None, None

    targ_labeled = _label_sal_field_objects(target, e_thresh, minsize_int, structure)
    pred_labeled = _label_sal_field_objects(
        prediction, e_thresh_pr, minsize_int, structure
    )
    if targ_labeled is None or pred_labeled is None:
        print("No Objects Found: no qualifying objects above event thresholds")
        return no_object_xr, None, None

    targ_labeled_array, targ_num_features, targ_size = targ_labeled
    pred_labeled_array, pred_num_features, pred_size = pred_labeled

    sal_amplitude = (
        2.0
        * (np.nanmean(prediction) - np.nanmean(target))
        / (np.nanmean(prediction) + np.nanmean(target))
    )

    max_d = np.sqrt(target.shape[0] ** 2 + target.shape[1] ** 2)
    targ_weights = np.nan_to_num(target - np.nanmin(target), nan=0)
    targ_com = sp.ndimage.center_of_mass(targ_weights)
    pred_weights = np.nan_to_num(prediction - np.nanmin(prediction), nan=0)
    pred_com = sp.ndimage.center_of_mass(pred_weights)
    diff_com = np.sqrt(
        (pred_com[1] - targ_com[1]) ** 2 + (pred_com[0] - targ_com[0]) ** 2
    )
    loc1 = np.abs(diff_com) / max_d

    targ_index = np.arange(1, targ_num_features + 1)
    pred_index = np.arange(1, pred_num_features + 1)
    targ_total = sp.ndimage.sum_labels(target, targ_labeled_array, targ_index)
    pred_total = sp.ndimage.sum_labels(prediction, pred_labeled_array, pred_index)

    targ_obj_com = _object_centres_of_mass(targ_weights, targ_labeled_array, targ_index)
    pred_obj_com = _object_centres_of_mass(pred_weights, pred_labeled_array, pred_index)
    targ_dist_com = np.hypot(
        targ_obj_com[:, 1] - targ_com[1], targ_obj_com[:, 0] - targ_com[0]
    )
    pred_dist_com = np.hypot(
        pred_obj_com[:, 1] - pred_com[1], pred_obj_com[:, 0] - pred_com[0]
    )

    targ_wadist_com = (targ_total * np.abs(targ_dist_com)).sum() / targ_total.sum()
    pred_wadist_com = (pred_total * np.abs(pred_dist_com)).sum() / pred_total.sum()
    loc2 = 2 * np.abs(pred_wadist_com - targ_wadist_com) / max_d
    sal_location = loc1 + loc2

    targ_max_vals = _object_maxima(target, targ_labeled_array, targ_num_features)
    pred_max_vals = _object_maxima(prediction, pred_labeled_array, pred_num_features)
    targ_vol = targ_total / targ_max_vals
    pred_vol = pred_total / pred_max_vals
    targ_wa_vol = (targ_total * targ_vol).sum() / targ_total.sum()
    pred_wa_vol = (pred_total * pred_vol).sum() / pred_total.sum()
    sal_structure = 2 * (pred_wa_vol - targ_wa_vol) / (pred_wa_vol + targ_wa_vol)

    sal_xarray = xr.Dataset(
        {
            "sal_s": sal_structure,
            "sal_a": sal_amplitude,
            "sal_l": sal_location,
            "sal_l1": loc1,
            "sal_l2": loc2,
            "sal_targ_num": targ_num_features,
            "sal_pred_num": pred_num_features,
        }
    )
    targ_object_xarray = _build_sal_object_dataset(
        targ_obj_com, targ_max_vals, targ_size, targ_labeled_array
    )
    pred_object_xarray = _build_sal_object_dataset(
        pred_obj_com, pred_max_vals, pred_size, pred_labeled_array
    )
    return sal_xarray, targ_object_xarray, pred_object_xarray


# SPDX-FileCopyrightText: 2026 Klima consulting
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 2.
def make_mask(
    data: np.ndarray | xr.DataArray,
    e_thresh: float | np.ndarray | xr.DataArray,
    relation: str = "gt",
) -> np.ndarray | xr.DataArray:
    """
    Convert input array into a boolean mask based on ``e_thresh`` and ``relation``.

    Parameters
    ----------
    data : np.ndarray | xr.DataArray
        Array of numeric values.
    e_thresh : float | np.ndarray | xr.DataArray
        Event threshold defining a binary event.
    relation : str, default 'gt'
        Comparison operator: ``'gt'``, ``'ge'``, ``'lt'``, ``'le'``, ``'eq'``, ``'ne'``.

    Returns
    -------
    np.ndarray | xr.DataArray
        Boolean mask with the same type/shape as ``data``.
    """
    comparison_map = {
        "gt": lambda x, t: x > t,
        "lt": lambda x, t: x < t,
        "ge": lambda x, t: x >= t,
        "le": lambda x, t: x <= t,
        "eq": lambda x, t: x == t,
        "ne": lambda x, t: x != t,
    }

    if relation not in comparison_map:
        raise ValueError(
            f"relation must be one of {list(comparison_map.keys())}, got '{relation}'"
        )

    return comparison_map[relation](data, e_thresh) & np.isfinite(data)


def _sfss_2d_fields(
    prediction: np.ndarray,
    target: np.ndarray,
    e_thresh: float,
    relation: str = "gt",
    window: int = 1,
) -> np.ndarray:
    """
    Compute SFSS of each 2D field in NumPy arrays shaped ``[..., lat, lon]``.

    Parameters
    ----------
    prediction : np.ndarray
        Prediction fields array.
    target : np.ndarray
        Target fields array with matching shape.
    e_thresh : float
        Event threshold defining binary exceedances.
    relation : str, default 'gt'
        Comparison operator passed to ``make_mask``.
    window : int, default 1
        Square neighborhood window size in grid points.

    Returns
    -------
    np.ndarray
        Array of SFSS values over leading dimensions.
    """
    axes = (-2, -1)
    prediction_bin = np.asarray(
        make_mask(prediction, e_thresh, relation=relation), dtype=float
    )
    target_bin = np.asarray(make_mask(target, e_thresh, relation=relation), dtype=float)

    prediction_frac = sp.ndimage.uniform_filter(
        prediction_bin, size=window, axes=axes, mode="constant", cval=0.0
    )
    target_frac = sp.ndimage.uniform_filter(
        target_bin, size=window, axes=axes, mode="constant", cval=0.0
    )

    mse = ((prediction_frac - target_frac) ** 2).mean(axis=axes)
    mse_ref = (prediction_frac**2).mean(axis=axes) + (target_frac**2).mean(axis=axes)

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(mse_ref != 0, 1.0 - mse / mse_ref, np.nan)


# SPDX-FileCopyrightText: 2026 Klima consulting
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 2.
def compute_sfss_2d_xr(
    prediction: xr.DataArray,
    target: xr.DataArray,
    var: str,
    e_thresh: float | None = None,
    relation: str = "gt",
    window: int = 1,
    lat_name: str = "lat",
    lon_name: str = "lon",
    member_name: str | None = None,
    **kwargs: Any,
) -> xr.Dataset:
    """
    Compute Spatial Fractions Skill Score (SFSS) over 2D slices of xarray DataArrays.

    Roberts, N. M., & Lean, H. W. (2008). Scale-Selective Verification of
    Rainfall Accumulations from High-Resolution Forecasts of Convective Events.

    Copyright (c) 2026 Klima consulting
    License: MIT (see THIRD_PARTY_NOTICES.md)

    Parameters
    ----------
    prediction : xr.DataArray
        N-dimensional prediction DataArray containing ``lat_name`` and ``lon_name``.
    target : xr.DataArray
        N-dimensional target DataArray with matching spatial dimensions.
    var : str
        Variable name to store in the returned Dataset.
    e_thresh : float | None, optional
        Event threshold defining binary events (legacy alias ``eThresh``).
    relation : str, default 'gt'
        Comparison operator: ``'gt'``, ``'ge'``, ``'lt'``, ``'le'``, ``'eq'``, ``'ne'``.
    window : int, default 1
        Square neighborhood size in grid points.
    lat_name : str, default 'lat'
        Latitude/vertical dimension name.
    lon_name : str, default 'lon'
        Longitude/horizontal dimension name.
    member_name : str | None, optional
        Optional ensemble member dimension name.
    **kwargs : Any
        Supports legacy keyword alias ``eThresh``.

    Returns
    -------
    xr.Dataset
        Dataset containing SFSS values over leading dimensions.
    """
    if "eThresh" in kwargs:
        e_thresh = kwargs.pop("eThresh")
    _raise_unexpected_kwargs(kwargs)
    if e_thresh is None:
        raise TypeError("compute_sfss_2d_xr() missing required argument: 'e_thresh'")

    if not isinstance(target, xr.DataArray) and not isinstance(
        prediction, xr.DataArray
    ):
        raise ValueError(
            f"input type error, expected xr.DataArray but got: T {type(target)}, P {type(prediction)}"
        )

    prediction, target = _align_spatial_field_pair(
        prediction, target, lat_name, lon_name, member_name
    )

    sfss_out = xr.apply_ufunc(
        _sfss_2d_fields,
        prediction,
        target,
        input_core_dims=[[lat_name, lon_name], [lat_name, lon_name]],
        output_core_dims=[[]],
        kwargs={"e_thresh": e_thresh, "relation": relation, "window": window},
        dask="parallelized",
        output_dtypes=[np.float64],
    )
    return xr.Dataset({var: sfss_out})


compute_sfss2D_xr = compute_sfss_2d_xr


_BIVARIATE_DISTANCE_LIST = ["pss", "jsd", "lhd", "alhd"]


def _bivariate_bin_edges(
    a0: np.ndarray,
    a1: np.ndarray,
    bins_arr: np.ndarray | None,
    nbins: int,
    bin_target_only: bool,
) -> np.ndarray:
    """Return bin edges for one variable of a bivariate histogram."""
    if isinstance(bins_arr, np.ndarray):
        return bins_arr
    if nbins < 1:
        raise ValueError(f"Error: nbins not a positive integer: {nbins}")
    nbins = int(nbins)
    if bin_target_only:
        # Fit bins to target truth only so same for all prediction model comparisons
        lo, hi = np.nanmin(a0), np.nanmax(a0)
    else:
        # Fit bins to target truth and prediction so entire distributions are captured
        lo = min(np.nanmin(a0), np.nanmin(a1))
        hi = max(np.nanmax(a0), np.nanmax(a1))
    return np.linspace(lo, hi, nbins + 1)


def _bivariate_hist_counts(
    ax: np.ndarray,
    ay: np.ndarray,
    edges_x: np.ndarray,
    edges_y: np.ndarray,
) -> np.ndarray:
    """
    Vectorised 2D histogram counts for many columns at once.

    ax, ay have shape (nsamples, npoints); returns counts of shape
    (npoints, nbins_x, nbins_y). Bin edge handling matches np.histogram
    (right-most bin is closed). Pairs where either value is NaN or outside
    the bin range are ignored.
    """
    nx = len(edges_x) - 1
    ny = len(edges_y) - 1
    npts = ax.shape[1]

    ix = np.searchsorted(edges_x, ax, side="right") - 1
    iy = np.searchsorted(edges_y, ay, side="right") - 1
    ix[ax == edges_x[-1]] = nx - 1
    iy[ay == edges_y[-1]] = ny - 1

    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    flat = np.arange(npts)[None, :] * (nx * ny) + ix * ny + iy
    counts = np.bincount(flat[valid], minlength=npts * nx * ny)
    return counts.reshape(npts, nx, ny)


def _bivariate_metric_from_counts(
    pcount: np.ndarray,
    qcount: np.ndarray,
    bin_area: np.ndarray,
    typedistance: str,
    min_freq: int,
) -> np.ndarray:
    """
    Compute a bivariate distribution metric from 2D histogram counts.

    pcount, qcount have shape (npoints, nbins_x, nbins_y); returns (npoints,).
    """
    npts = pcount.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        # Equivalent to np.histogram2d(density=True) then normalise so sums to 1
        phist = pcount / bin_area
        qhist = qcount / bin_area
        phist = phist / phist.sum(axis=(1, 2), keepdims=True)
        qhist = qhist / qhist.sum(axis=(1, 2), keepdims=True)

        if typedistance == "pss":
            return np.sum(np.minimum(phist, qhist), axis=(1, 2)).astype(float)

        if typedistance == "jsd":
            return np.asarray(
                jensenshannon(phist.reshape(npts, -1), qhist.reshape(npts, -1), axis=1),
                dtype=float,
            )

        # lhd / alhd: filter out sparse bins and avoid log(0)
        eps = 1e-10
        valid_bins = (pcount > min_freq) & (qcount > min_freq)
        phist = np.clip(np.where(valid_bins, phist, np.nan), eps, None)
        qhist = np.clip(np.where(valid_bins, qhist, np.nan), eps, None)

        if typedistance == "lhd":
            log_diff = (10.0 * (np.log10(phist) - np.log10(qhist))) ** 2
            return np.sqrt(np.nanmean(log_diff, axis=(1, 2))).astype(float)

        # alhd: LHD using abs(diff) method instead of rmse method
        log_diff = 10.0 * np.abs(np.log10(phist) - np.log10(qhist))
        return np.nanmean(log_diff, axis=(1, 2)).astype(float)


@dataclass(frozen=True)
class _BivariatePdfConfig:
    """
    Bundled histogram and metric options for bivariate PDF evaluation.
    """

    bins_x: np.ndarray | None = None
    bins_y: np.ndarray | None = None
    nbins: int | tuple[int, int] = 50
    bin_target_only: bool = True
    typedistance: str = "pss"
    print_bins: bool = False
    min_freq: int = 10


def calc_bivariate_pdf_metric_nparray(
    arr0_x: np.ndarray,
    arr0_y: np.ndarray,
    arr1_x: np.ndarray,
    arr1_y: np.ndarray,
    axis: int | None = 0,
    bins_x: np.ndarray | None = None,
    bins_y: np.ndarray | None = None,
    nbins: int | tuple[int, int] = 50,
    bin_target_only: bool = True,
    typedistance: str = "pss",
    min_freq: int = 10,
    **kwargs: Any,
) -> np.ndarray | float:
    """
    Calculate bivariate (joint) distribution comparison metrics between NumPy arrays.

    Builds 2D histograms of ``(x, y)`` for target and prediction, then computes
    the requested distance or similarity metric between the joint distributions.

    Parameters
    ----------
    arr0_x, arr0_y : np.ndarray
        Target (truth) arrays for variables x and y (same shape).
    arr1_x, arr1_y : np.ndarray
        Prediction arrays for variables x and y (same shape as target).
    axis : int or None, default 0
        ``None`` computes over all axes; ``0`` computes along axis 0.
    bins_x, bins_y : np.ndarray or None, optional
        Explicit bin edges for x and y (else use ``nbins``).
    nbins : int or tuple[int, int], default 50
        Number of bins per variable when explicit bin edges are omitted.
    bin_target_only : bool, default True
        Fit automatic bin edges on target only when True, else both arrays.
    typedistance : str, default 'pss'
        Metric type (``'pss'``, ``'jsd'``, ``'lhd'``, ``'alhd'``).
    min_freq : int, default 10
        Minimum 2D bin count threshold for LHD/ALHD.
    **kwargs : Any
        Optional tuning parameters: ``print_bins`` (legacy ``printBins``),
        ``max_chunk_bins`` (default ``20_000_000``), and ``max_chunk_values``
        (default ``20_000_000``).

    Returns
    -------
    np.ndarray | float
        Array of distribution comparison metrics or a single float.
    """
    print_bins = bool(kwargs.pop("print_bins", kwargs.pop("printBins", False)))
    max_chunk_bins = int(kwargs.pop("max_chunk_bins", 20_000_000))
    max_chunk_values = int(kwargs.pop("max_chunk_values", 20_000_000))
    _raise_unexpected_kwargs(kwargs)

    if typedistance not in _BIVARIATE_DISTANCE_LIST:
        raise ValueError(
            f"Error: typedistance not recognised for bivariate metric: "
            f"{typedistance}. Options: {_BIVARIATE_DISTANCE_LIST}"
        )

    if axis not in (None, 0):
        raise ValueError(f"Error: axis not recognised as None or 0: {axis}")

    shapes = {a.shape for a in (arr0_x, arr0_y, arr1_x, arr1_y)}
    if len(shapes) != 1:
        raise ValueError(
            f"Error: Shape mismatch: arr0_x {arr0_x.shape}, arr0_y {arr0_y.shape}, "
            f"arr1_x {arr1_x.shape}, arr1_y {arr1_y.shape}"
        )

    nbins_x, nbins_y = (nbins, nbins) if isinstance(nbins, int) else nbins
    edges_x = _bivariate_bin_edges(arr0_x, arr1_x, bins_x, nbins_x, bin_target_only)
    edges_y = _bivariate_bin_edges(arr0_y, arr1_y, bins_y, nbins_y, bin_target_only)

    if print_bins:
        print(f"x edges: {edges_x[0]}, {edges_x[1]},... {edges_x[-1]}")
        print(f"y edges: {edges_y[0]}, {edges_y[1]},... {edges_y[-1]}")
        print(f"nbins: {len(edges_x) - 1} x {len(edges_y) - 1}")

    if axis == 0 and arr0_x.ndim < 2:
        axis = None

    if axis is None:
        out_shape: tuple[int, ...] = ()
        flat = [a.reshape(-1, 1) for a in (arr0_x, arr0_y, arr1_x, arr1_y)]
    else:
        out_shape = arr0_x.shape[1:]
        flat = [a.reshape(a.shape[0], -1) for a in (arr0_x, arr0_y, arr1_x, arr1_y)]
    a0x, a0y, a1x, a1y = flat

    bin_area = np.outer(np.diff(edges_x), np.diff(edges_y))[None, :, :]
    npts = a0x.shape[1]
    nb = bin_area.size
    nsamples = max(1, a0x.shape[0])
    chunk = max(1, min(int(max_chunk_bins // nb), int(max_chunk_values // nsamples)))

    dist_flat = np.empty(npts, dtype=float)
    for start in range(0, npts, chunk):
        sl = slice(start, min(start + chunk, npts))
        pcount = _bivariate_hist_counts(a0x[:, sl], a0y[:, sl], edges_x, edges_y)
        qcount = _bivariate_hist_counts(a1x[:, sl], a1y[:, sl], edges_x, edges_y)
        dist_flat[sl] = _bivariate_metric_from_counts(
            pcount, qcount, bin_area, typedistance, min_freq
        )

    if axis is None:
        return float(dist_flat[0])
    return dist_flat.reshape(out_shape)


def _get_pdf_input_da(
    ds: xr.Dataset,
    var: str,
    index_fn: Callable[..., xr.Dataset | xr.DataArray] | None,
    season: str | None,
    index_kwargs: dict[str, Any],
) -> xr.DataArray:
    """
    Season-filter or apply ``index_fn`` to ``ds`` and return the DataArray for ``var``.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset.
    var : str
        Variable name to extract.
    index_fn : Callable[..., xr.Dataset | xr.DataArray] | None
        Optional index function applied before extracting ``var``.
    season : str | None
        Optional season/month filter.
    index_kwargs : dict[str, Any]
        Additional keyword arguments passed to ``index_fn``.

    Returns
    -------
    xr.DataArray
        Extracted DataArray for ``var``.
    """
    if index_fn is None:
        return filter_by_monthseason(ds, season)[var]

    call_kwargs = dict(index_kwargs)
    if season is not None and "season" not in call_kwargs:
        call_kwargs["season"] = season
    if "var" not in call_kwargs:
        call_kwargs["var"] = var

    ds_idx = index_fn(ds, **call_kwargs)
    if isinstance(ds_idx, xr.Dataset):
        return ds_idx[var]
    return ds_idx


def _align_bivariate_inputs(
    tx: xr.DataArray,
    ty: xr.DataArray,
    px: xr.DataArray,
    py: xr.DataArray,
    var_x: str,
    var_y: str,
    member_name: str | None,
    emean: bool,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    Validate variable dims and broadcast/average ensemble member dims for bivariate PDF.

    Parameters
    ----------
    tx, ty : xr.DataArray
        Target DataArrays for ``var_x`` and ``var_y``.
    px, py : xr.DataArray
        Prediction DataArrays for ``var_x`` and ``var_y``.
    var_x, var_y : str
        Variable names for error messages.
    member_name : str | None
        Optional ensemble member dimension name.
    emean : bool
        If True, average predictions over ``member_name``.

    Returns
    -------
    tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]
        Aligned ``(tx, ty, px, py)`` DataArrays with matching shapes.
    """
    for name, da_x, da_y in (("target", tx, ty), ("prediction", px, py)):
        if set(da_x.dims) != set(da_y.dims):
            raise ValueError(
                f"Error: {name} dims differ between {var_x} {da_x.dims} "
                f"and {var_y} {da_y.dims}."
            )
    ty = ty.transpose(*tx.dims)
    py = py.transpose(*px.dims)

    if (
        member_name is not None
        and member_name in px.dims
        and member_name not in tx.dims
    ):
        if emean:
            px = px.mean(dim=member_name)
            py = py.mean(dim=member_name)
        else:
            tx = tx.expand_dims({member_name: px[member_name]}).broadcast_like(px)
            ty = ty.expand_dims({member_name: py[member_name]}).broadcast_like(py)

    if tx.shape != px.shape or ty.shape != py.shape:
        raise ValueError(
            f"Error: Shape mismatch: Target ({tx.shape}, {ty.shape}), "
            f"Prediction ({px.shape}, {py.shape}). "
            f"Specify member_name if ensemble prediction."
        )
    return tx, ty, px, py


def calc_bivariate_pdf_metric_xr(
    x0: xr.Dataset,
    x1: xr.Dataset,
    var_x: str,
    var_y: str,
    dim: str | tuple[str, ...] | None = None,
    index_fn: Callable[..., xr.Dataset | xr.DataArray] | None = None,
    season: str | None = None,
    member_name: str | None = None,
    emean: bool = False,
    nbins: int | tuple[int, int] = 50,
    typedistance: str = "pss",
    **kwargs: Any,
) -> xr.Dataset:
    """
    Compute bivariate (joint) distribution comparison metrics for two variables.

    Bivariate analogue of ``calc_pdf_metric_xr``: filters by season, handles
    ensemble member dimensions, and compares joint ``(var_x, var_y)``
    distributions of target and prediction.

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset.
    var_x, var_y : str
        Names of the two variables whose joint distribution is analysed.
    dim : str or tuple of str or None, optional
        Dimensions to compute distance over (None flattens all dimensions).
    index_fn : Callable[..., xr.Dataset | xr.DataArray] or None, optional
        Optional index function applied per variable before metric computation.
    season : str | None, optional
        Optional season or month filter.
    member_name : str | None, optional
        Name of ensemble member dimension.
    emean : bool, default False
        If True, average predictions over ``member_name``.
    nbins : int or tuple[int, int], default 50
        Number of bins per variable when explicit bin edges are omitted.
    typedistance : str, default 'pss'
        Metric type (``'pss'``, ``'jsd'``, ``'lhd'``, ``'alhd'``).
    **kwargs : Any
        Optional histogram settings (``bins_x``, ``bins_y``,
        ``bin_target_only: bool = True``, ``print_bins: bool = False`` / legacy
        ``printBins``, ``min_freq: int = 10``) and additional keyword arguments
        forwarded to ``index_fn``.

    Returns
    -------
    xr.Dataset
        Dataset of distribution comparison metrics stored under ``f"{var_x}_{var_y}"``.
    """
    call_extra = dict(kwargs)
    cfg = _BivariatePdfConfig(
        bins_x=call_extra.pop("bins_x", None),
        bins_y=call_extra.pop("bins_y", None),
        nbins=nbins,
        bin_target_only=bool(call_extra.pop("bin_target_only", True)),
        typedistance=typedistance,
        print_bins=bool(
            call_extra.pop("print_bins", call_extra.pop("printBins", False))
        ),
        min_freq=int(call_extra.pop("min_freq", 10)),
    )

    if cfg.typedistance not in _BIVARIATE_DISTANCE_LIST:
        raise ValueError(
            f"Error: typedistance not recognised for bivariate metric: "
            f"{cfg.typedistance}. Options: {_BIVARIATE_DISTANCE_LIST}"
        )

    out_name = f"{var_x}_{var_y}"
    tx = _get_pdf_input_da(x0, var_x, index_fn, season, call_extra)
    ty = _get_pdf_input_da(x0, var_y, index_fn, season, call_extra)
    px = _get_pdf_input_da(x1, var_x, index_fn, season, call_extra)
    py = _get_pdf_input_da(x1, var_y, index_fn, season, call_extra)

    tx, ty, px, py = _align_bivariate_inputs(
        tx, ty, px, py, var_x, var_y, member_name, emean
    )
    dim_tuple = _normalize_pdf_dims(list(px.dims), dim)
    output_dims = [d for d in px.dims if d not in dim_tuple]

    if any(da.chunks is not None for da in (tx, ty, px, py)):
        return _calc_bivariate_pdf_metric_xr_dask(
            tx,
            ty,
            px,
            py,
            out_name=out_name,
            dim_tuple=dim_tuple,
            output_dims=output_dims,
            config=cfg,
        )

    metric_kwargs: dict[str, Any] = dict(
        bins_x=cfg.bins_x,
        bins_y=cfg.bins_y,
        nbins=cfg.nbins,
        bin_target_only=cfg.bin_target_only,
        typedistance=cfg.typedistance,
        print_bins=cfg.print_bins,
        min_freq=cfg.min_freq,
    )

    if not output_dims:
        dist_out = calc_bivariate_pdf_metric_nparray(
            tx.values, ty.values, px.values, py.values, axis=None, **metric_kwargs
        )
        return xr.Dataset({out_name: dist_out})

    ordered_dims = list(dim_tuple) + output_dims
    arrs = [da.transpose(*ordered_dims) for da in (tx, ty, px, py)]
    pred_ref = arrs[2]
    output_shape = pred_ref.shape[len(dim_tuple) :]
    tx_flat, ty_flat, px_flat, py_flat = (
        da.values.reshape(-1, *output_shape) for da in arrs
    )

    dist_out = calc_bivariate_pdf_metric_nparray(
        tx_flat, ty_flat, px_flat, py_flat, axis=0, **metric_kwargs
    )
    dist_out_xr = xr.Dataset({out_name: (output_dims, dist_out)})
    _restore_output_coords(dist_out_xr, pred_ref, output_dims)
    return dist_out_xr


def _compute_bivariate_dask_edges(
    tx: xr.DataArray,
    ty: xr.DataArray,
    px: xr.DataArray,
    py: xr.DataArray,
    config: _BivariatePdfConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute global ``(edges_x, edges_y)`` over Dask arrays in one compute pass.

    Parameters
    ----------
    tx, ty, px, py : xr.DataArray
        Target and prediction DataArrays for x and y.
    config : _BivariatePdfConfig
        Bivariate PDF binning configuration.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Global 1D bin edge arrays ``(edges_x, edges_y)``.
    """
    import dask
    import dask.array as dsa

    nbins_x, nbins_y = (
        (config.nbins, config.nbins) if isinstance(config.nbins, int) else config.nbins
    )
    edges: dict[str, np.ndarray] = {}
    pending: dict[str, tuple[int, list[Any]]] = {}
    for key, bins, nb, a0, a1 in (
        ("x", config.bins_x, nbins_x, tx, px),
        ("y", config.bins_y, nbins_y, ty, py),
    ):
        if isinstance(bins, np.ndarray):
            edges[key] = bins
            continue
        if nb < 1:
            raise ValueError(f"Error: nbins not a positive integer: {nb}")
        srcs = [a0] if config.bin_target_only else [a0, a1]
        reds: list[Any] = []
        for a in srcs:
            d = dsa.asarray(a.data)
            reds += [dsa.nanmin(d), dsa.nanmax(d)]
        pending[key] = (int(nb), reds)

    if pending:
        computed = dask.compute(*[r for _, reds in pending.values() for r in reds])
        idx = 0
        for key, (nb, reds) in pending.items():
            vals = computed[idx : idx + len(reds)]
            idx += len(reds)
            edges[key] = np.linspace(min(vals[0::2]), max(vals[1::2]), nb + 1)

    return edges["x"], edges["y"]


def _calc_bivariate_pdf_metric_xr_dask(
    tx: xr.DataArray,
    ty: xr.DataArray,
    px: xr.DataArray,
    py: xr.DataArray,
    out_name: str,
    dim_tuple: tuple[str, ...],
    output_dims: list[Any],
    config: _BivariatePdfConfig,
    chunk_size: str = "32MiB",
) -> xr.Dataset:
    """
    Dask-aware path of ``calc_bivariate_pdf_metric_xr``: never gathers full arrays.

    Parameters
    ----------
    tx, ty, px, py : xr.DataArray
        Target and prediction DataArrays for x and y.
    out_name : str
        Output variable name in the returned Dataset.
    dim_tuple : tuple[str, ...]
        Core dimensions over which the joint PDF metric is computed.
    output_dims : list[Any]
        Remaining dimensions preserved in the output Dataset.
    config : _BivariatePdfConfig
        Histogram and metric configuration.
    chunk_size : str, default '32MiB'
        Target Dask block size when rechunking output dimensions.

    Returns
    -------
    xr.Dataset
        Dataset containing the bivariate PDF metric.
    """
    import dask
    import dask.array as dsa

    edges_x, edges_y = _compute_bivariate_dask_edges(tx, ty, px, py, config)
    if config.print_bins:
        print(f"x edges: {edges_x[0]}, {edges_x[1]},... {edges_x[-1]}")
        print(f"y edges: {edges_y[0]}, {edges_y[1]},... {edges_y[-1]}")
        print(f"nbins: {len(edges_x) - 1} x {len(edges_y) - 1}")

    if not output_dims:

        def _counts(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return _bivariate_hist_counts(
                np.asarray(a).reshape(-1, 1),
                np.asarray(b).reshape(-1, 1),
                edges_x,
                edges_y,
            )[0]

        def _summed_counts(da_x: xr.DataArray, da_y: xr.DataArray) -> Any:
            ax = dsa.asarray(da_x.data)
            ay = dsa.asarray(da_y.data).rechunk(ax.chunks)
            parts = [
                dask.delayed(_counts)(bx, by)
                for bx, by in zip(ax.to_delayed().ravel(), ay.to_delayed().ravel())
            ]
            return dask.delayed(sum)(parts)

        pcount, qcount = dask.compute(_summed_counts(tx, ty), _summed_counts(px, py))
        bin_area = np.outer(np.diff(edges_x), np.diff(edges_y))[None, :, :]
        dist_out = float(
            _bivariate_metric_from_counts(
                pcount[None],
                qcount[None],
                bin_area,
                config.typedistance,
                config.min_freq,
            )[0]
        )
        return xr.Dataset({out_name: dist_out})

    chunk_spec: dict[str, Any] = {d: -1 for d in dim_tuple}
    chunk_spec.update({d: "auto" for d in output_dims})
    with dask.config.set({"array.chunk-size": chunk_size}):
        data_chunks = cast(
            tuple[tuple[int, ...], ...], px.variable.chunk(chunk_spec).chunks
        )
    common_chunks = dict(zip(px.dims, data_chunks))
    tx, ty, px, py = (da.chunk(common_chunks) for da in (tx, ty, px, py))

    n_core = len(dim_tuple)

    def _block(
        a0x: np.ndarray, a0y: np.ndarray, a1x: np.ndarray, a1y: np.ndarray
    ) -> np.ndarray:
        src = list(range(a0x.ndim - n_core, a0x.ndim))
        dst = list(range(n_core))
        arrs = [np.moveaxis(a, src, dst) for a in (a0x, a0y, a1x, a1y)]
        out_shape = arrs[0].shape[n_core:]
        n_total = int(np.prod(arrs[0].shape[:n_core]))
        f0x, f0y, f1x, f1y = (a.reshape(n_total, *out_shape) for a in arrs)
        res = calc_bivariate_pdf_metric_nparray(
            f0x,
            f0y,
            f1x,
            f1y,
            axis=0,
            bins_x=edges_x,
            bins_y=edges_y,
            typedistance=config.typedistance,
            print_bins=False,
            min_freq=config.min_freq,
        )
        return np.asarray(res, dtype=float).reshape(out_shape)

    core = list(dim_tuple)
    result = xr.apply_ufunc(
        _block,
        tx,
        ty,
        px,
        py,
        input_core_dims=[core, core, core, core],
        output_core_dims=[[]],
        dask="parallelized",
        output_dtypes=[float],
    ).transpose(*output_dims)

    dist_out_xr = xr.Dataset({out_name: (output_dims, result.data)})
    _restore_output_coords(dist_out_xr, px, output_dims)
    return dist_out_xr
