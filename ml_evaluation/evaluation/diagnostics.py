# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

# NOTE: This module contains third-party code distributed under the MIT License.
# Each third-party function is marked with an SPDX header immediately above its
# definition. Full copyright notices and license texts are in
# THIRD_PARTY_NOTICES.md (the project's own license is in LICENSE).

from __future__ import annotations

import warnings

from collections.abc import Hashable
from typing import Any, Callable, Literal, NamedTuple, cast, overload

import numpy as np
import scipy as sp
import xarray as xr
from numpy import fft
from scipy.stats import (
    wasserstein_distance as scipy_wasserstein_distance,
)
from scipy.signal import coherence, welch
from scipy.spatial.distance import jensenshannon

from ml_evaluation.evaluation.utils import (
    filter_by_monthseason,
    xr_spearman_corr,
)
from ml_evaluation.transformations import spatial_dims

# Reference index values with a magnitude below this are treated as zero when
# dividing by them (relative bias, ratio): the result is NaN, not inf. Kept tiny
# because indices are in physical units (e.g. pr in kg m-2 s-1, ~1e-5 per mm/day).
_DIV_EPS = 1e-12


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
    rmse_flag = True
    if mae or mse:
        rmse_flag = False

    if mae and mse:
        raise ValueError("Error: mae and mse can't both be True")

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

    diff = x1_index - x0_index

    error_result: xr.Dataset | xr.DataArray
    if dim is None:
        if rmse_flag or mse:
            error_result = (diff**2).mean()
        elif mae:
            error_result = abs(diff).mean()
    else:
        if rmse_flag or mse:
            error_result = (diff**2).mean(dim=dim)
        elif mae:
            error_result = abs(diff).mean(dim=dim)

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
        max_ll = max(ny, nx)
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
    if not step > 0:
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
          ``max(ny, nx) // 2`` bins. On a rectangular grid the outer bins are
          only partly sampled, and the same bin mixes different physical
          scales along x and y. No wavenumber coord.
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
        raise ValueError("Error: can't handle x1 with more than one extra dim than x0")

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
    # ratio = psd_x0[var].values / np.maximum(psd_x1[var].values, 1e-30)
    # log_ratio = 10.0 * np.log10(np.maximum(ratio, 1e-30))
    # res = xr.Dataset({var: float(np.mean(log_ratio**2))})

    # check update for enxemble also copes with single member
    ratio = psd_x0[var] / psd_x1[var].clip(min=1e-30)
    log_ratio = 10.0 * np.log10(ratio.clip(min=1e-30))
    log_ratio_da = cast(xr.DataArray, log_ratio)
    # res = xr.Dataset({var: (log_ratio_da**2).mean(dim="wavenumber")}) # ERROR Should be sqrt!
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


def _welch_frequencies(
    ntime: int, fs: float, welch_kwargs: dict[str, Any]
) -> np.ndarray:
    """Frequencies returned by a Welch estimate on a series of length ntime."""
    freqs, _ = welch(np.zeros(ntime), fs=fs, **welch_kwargs)
    return freqs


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
    welch_kwargs = dict(
        nperseg=nperseg, noverlap=noverlap, window=window, detrend=detrend
    )

    x0_da = filter_by_monthseason(x0, season)[var]
    x1_da = filter_by_monthseason(x1, season)[var]

    freqs = _welch_frequencies(x0_da.sizes[time_dim], fs, welch_kwargs)

    def _psd_1d(arr: np.ndarray) -> np.ndarray:
        _, pxx = welch(arr, fs=fs, axis=-1, **welch_kwargs)
        return pxx

    def _apply(da: xr.DataArray) -> xr.DataArray:
        if da.chunks is not None:
            # Welch needs the whole time axis per chunk: shrink the other dims
            # so a chunk stays small instead of holding the full array.
            da = da.chunk({d: (-1 if d == time_dim else "auto") for d in da.dims})
        out = xr.apply_ufunc(
            _psd_1d,
            da,
            input_core_dims=[[time_dim]],
            output_core_dims=[["frequency"]],
            dask="parallelized",
            output_dtypes=[float],
            dask_gufunc_kwargs={
                "output_sizes": {"frequency": freqs.size},
                "allow_rechunk": True,
            },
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
        raise ValueError("Error: can't handle x1 with more than one extra dim than x0")

    welch_kwargs = dict(
        nperseg=nperseg, noverlap=noverlap, window=window, detrend=detrend
    )

    x0_da = filter_by_monthseason(x0, season)[var]
    x1_da = filter_by_monthseason(x1, season)[var]

    if not x0_da[time_dim].equals(x1_da[time_dim]):
        raise ValueError(
            f"Error: x0 and x1 must share the same {time_dim} coordinate "
            "(align them first, e.g. with transformations.align_dims)"
        )

    freqs = _welch_frequencies(x0_da.sizes[time_dim], fs, welch_kwargs)

    def _coh_1d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a, b = np.broadcast_arrays(a, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            _, cxy = coherence(a, b, fs=fs, axis=-1, **welch_kwargs)
        # Rounding can push exactly-coherent values a few ulps outside [0, 1]
        # (NaNs are preserved by np.clip)
        return np.clip(cxy, 0.0, 1.0)

    coh = xr.apply_ufunc(
        _coh_1d,
        x0_da,
        x1_da,
        input_core_dims=[[time_dim], [time_dim]],
        output_core_dims=[["frequency"]],
        join="exact",
        dask="parallelized",
        output_dtypes=[float],
        dask_gufunc_kwargs={
            "output_sizes": {"frequency": freqs.size},
            "allow_rechunk": True,
        },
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


# SPDX-FileCopyrightText: 2026 Klima consulting
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 2.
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
        # scipy's wasserstein_distance accepts weighted samples:
        # pass bin centers as "samples" and normalized counts as weights
        return float(
            scipy_wasserstein_distance(
                bin_centres, bin_centres, u_weights=phist, v_weights=qhist
            )
        )

    raise ValueError(f"Error: typedistance not supported from counts: {typedistance}")


def calc_pdf_metric_nparray(
    arr0: np.ndarray,
    arr1: np.ndarray,
    axis: int | None = 0,
    bins_arr: np.ndarray | None = None,
    nbins: int = 100,
    bin_target_only: bool = True,
    typedistance: str = "pss",
    printBins: bool = False,
    min_freq: int = 10,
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
    printBins : bool, default False
        True: Option to print info regarding number bins and edge values.
    min_freq : int, default 10
        Option for FCSS/LHD: filter out bins/frequencies <= min_freq.

    Returns
    -------
    np.ndarray or float
        Array of distribution comparison metrics or a single float.
    """
    distance_list = ["pss", "jsd", "fcss", "lhd", "alhd", "wdh", "wd"]
    if typedistance not in distance_list:
        raise ValueError(f"Error: typedistance not recognised: {typedistance}")

    axis_list = [None, 0]
    if axis not in axis_list:
        raise ValueError(f"Error: axis not recognised as None or 0: {axis}")

    dist_out: np.ndarray | float = np.nan

    if not isinstance(bins_arr, np.ndarray):
        bins_arr = None

    if bins_arr is None:
        if nbins < 1:
            raise ValueError(f"Error: nbins not a positive integer: {nbins}")
        nbins = int(nbins)
        arr_min = np.array([np.nanmin(arr0), np.nanmin(arr1)]).min()
        arr_max = np.array([np.nanmax(arr0), np.nanmax(arr1)]).max()
        if bin_target_only:
            # Fit bins to target truth only so same for all prediction model comparisons
            arr_min = np.nanmin(arr0)
            arr_max = np.nanmax(arr0)
            bins_arr = np.linspace(arr_min, arr_max, nbins + 1)
        else:
            # Fit bins to target truth and prediction so entire distributions are captured
            bins_arr = np.linspace(arr_min, arr_max, nbins + 1)

    if printBins and bins_arr is not None:
        print(f"edges: {bins_arr[0]}, {bins_arr[1]},... {bins_arr[-1]}")
        print(f"nbins: {len(bins_arr)-1}")

    if axis == 0 and len(arr0.shape) < 2:
        axis = None

    if axis is None:
        if typedistance == "wd":
            arr0_flat = arr0.reshape(np.prod(arr0.shape))
            arr1_flat = arr1.reshape(np.prod(arr1.shape))
            dist_out = float(scipy_wasserstein_distance(arr0_flat, arr1_flat))
        else:
            pfreq, _ = np.histogram(arr0, bins=bins_arr)
            qfreq, _ = np.histogram(arr1, bins=bins_arr)
            dist_out = _pdf_metric_from_counts(
                pfreq, qfreq, bins_arr, typedistance, min_freq
            )
    elif axis == 0:
        if typedistance == "pss":
            phist = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=True)[0], 0, arr0
            )
            qhist = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=True)[0], 0, arr1
            )

            # Normalise so sums to 1
            phist = phist / phist.sum(axis=0)
            qhist = qhist / qhist.sum(axis=0)

            dist_out = np.sum(np.minimum(phist, qhist), axis=0).astype(float)

        elif typedistance == "jsd":
            phist = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=True)[0], 0, arr0
            )
            qhist = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=True)[0], 0, arr1
            )

            # Normalise so sums to 1 at each grid point?
            phist = phist / phist.sum(axis=0)
            qhist = qhist / qhist.sum(axis=0)

            dist_out = jensenshannon(phist, qhist)
            # dist_out = dist_out.astype(float)

        elif typedistance == "fcss":
            phist = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=True)[0], 0, arr0
            )
            qhist = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=True)[0], 0, arr1
            )

            # Normalise so sums to 1
            phist = phist / phist.sum(axis=0)
            qhist = qhist / qhist.sum(axis=0)

            # Use bin midpoints as representative values
            bin_centres = (bins_arr[:-1] + bins_arr[1:]) / 2

            # Contribution to mean
            extra_dims = phist.ndim - 1
            bclen = bin_centres.shape[0]
            p_contrib = bin_centres.reshape(bclen, *([1] * extra_dims)) * phist
            q_contrib = bin_centres.reshape(bclen, *([1] * extra_dims)) * qhist

            # Fractional contribution to mean
            p_fcontrib = p_contrib / np.sum(p_contrib, axis=0)
            q_fcontrib = q_contrib / np.sum(q_contrib, axis=0)

            dist_vec = np.abs(q_fcontrib - p_fcontrib)
            dist_out = np.sum(dist_vec, axis=0).astype(float)

        elif typedistance == "lhd":
            phist = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=True)[0], 0, arr0
            )
            qhist = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=True)[0], 0, arr1
            )

            # Normalise so sums to 1
            phist = phist / phist.sum(axis=0)
            qhist = qhist / qhist.sum(axis=0)

            phist_freq = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=False)[0], 0, arr0
            )
            qhist_freq = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=False)[0], 0, arr1
            )

            # Add small epsilon to avoid log(0)
            # and filter out bins that contain too few values
            eps = 1e-10
            valid_bins = (phist_freq > min_freq) & (qhist_freq > min_freq)
            phist[~valid_bins] = np.nan
            qhist[~valid_bins] = np.nan
            phist = np.clip(phist, eps, None)
            qhist = np.clip(qhist, eps, None)
            # Logarithmic histogram distance, ignoring sparse bins
            log_diff = (10.0 * (np.log10(phist) - np.log10(qhist))) ** 2

            dist_out = np.sqrt(np.nanmean(log_diff, axis=0)).astype(float)

        elif typedistance == "alhd":
            phist = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=True)[0], 0, arr0
            )
            qhist = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=True)[0], 0, arr1
            )

            # Normalise so sums to 1
            phist = phist / phist.sum(axis=0)
            qhist = qhist / qhist.sum(axis=0)

            phist_freq = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=False)[0], 0, arr0
            )
            qhist_freq = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=False)[0], 0, arr1
            )

            # Add small epsilon to avoid log(0)
            # and filter out bins that contain too few values
            eps = 1e-10
            valid_bins = (phist_freq > min_freq) & (qhist_freq > min_freq)
            phist[~valid_bins] = np.nan
            qhist[~valid_bins] = np.nan
            phist = np.clip(phist, eps, None)
            qhist = np.clip(qhist, eps, None)

            # Logarithmic histogram distance, ignoring sparse bins
            log_diff = 10.0 * np.abs(np.log10(phist) - np.log10(qhist))

            dist_out = np.nanmean(log_diff, axis=0).astype(float)

        elif typedistance == "wdh":
            phist = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=True)[0], 0, arr0
            )
            qhist = np.apply_along_axis(
                lambda a: np.histogram(a, bins=bins_arr, density=True)[0], 0, arr1
            )

            # Normalise so sums to 1
            phist = phist / phist.sum(axis=0)
            qhist = qhist / qhist.sum(axis=0)

            # Use bin midpoints as representative values
            bin_centres = (bins_arr[:-1] + bins_arr[1:]) / 2

            # scipy's wasserstein_distance accepts weighted samples:
            # pass bin centers as "samples" and normalized counts as weights
            dist_out = np.full(np.prod(arr0.shape[1:]), np.nan)
            phist_flat = phist.reshape([phist.shape[0], np.prod(phist.shape[1:])])
            qhist_flat = qhist.reshape([qhist.shape[0], np.prod(qhist.shape[1:])])

            # Points with no valid data in either array (e.g. all-NaN masked
            # ocean pixels, or all values outside bins_arr) have NaN weights,
            # which scipy rejects: leave those as NaN, like the other metrics.
            valid_pts = np.isfinite(phist_flat).all(axis=0) & np.isfinite(
                qhist_flat
            ).all(axis=0)

            for ii in np.flatnonzero(valid_pts):
                dist_out[ii] = scipy_wasserstein_distance(
                    bin_centres,
                    bin_centres,
                    u_weights=phist_flat[:, ii],
                    v_weights=qhist_flat[:, ii],
                )

            dist_out = dist_out.reshape(arr0.shape[1:])

        elif typedistance == "wd":
            dist_out = np.zeros(np.prod(arr0.shape[1:]))
            arr0_flat_2d = arr0.reshape(arr0.shape[0], np.prod(arr0.shape[1:]))
            arr1_flat_2d = arr1.reshape(arr1.shape[0], np.prod(arr1.shape[1:]))
            for ii in range(np.prod(arr0.shape[1:])):
                dist_out[ii] = scipy_wasserstein_distance(
                    arr0_flat_2d[:, ii], arr1_flat_2d[:, ii]
                )

            dist_out = dist_out.reshape(arr0.shape[1:])

    return dist_out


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
    bin_target_only: bool = True,
    printBins: bool = False,
    typedistance: str = "pss",
    min_freq: int = 10,
    **index_kwargs: Any,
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
    bin_target_only : bool, default True
        True: base nbins range on target truth range only.
        False: base range on truth and prediction range combined.
    printBins : bool, default False
        Option to print details regarding bins and edges.
    typedistance : str, default 'pss'
        Type of distance or score to compute ('pss', 'jsd', 'fcss', 'lhd', 'alhd', 'wdh', 'wd').
    min_freq : int, default 10
        Minimum frequency threshold to filter out sparse bins in LHD.
    **index_kwargs : Any
        Additional keyword arguments passed to the index function.

    Returns
    -------
    xr.Dataset
        Dataset of distribution comparison metrics.
    """
    distance_list = ["pss", "jsd", "fcss", "lhd", "alhd", "wdh", "wd"]
    if typedistance not in distance_list:
        raise ValueError(f"Error: typedistance not recognised: {typedistance}")

    target_xr: xr.DataArray
    prediction_xr: xr.DataArray

    if index_fn is None:
        target_xr = filter_by_monthseason(x0, season)[var]
        prediction_xr = filter_by_monthseason(x1, season)[var]
    else:
        call_kwargs = dict(index_kwargs)
        if season is not None and "season" not in call_kwargs:
            call_kwargs["season"] = season
        if var is not None and "var" not in call_kwargs:
            call_kwargs["var"] = var

        x0_idx = index_fn(x0, **call_kwargs)
        x1_idx = index_fn(x1, **call_kwargs)

        if isinstance(x0_idx, xr.Dataset):
            target_xr = x0_idx[var]
        else:
            target_xr = x0_idx

        if isinstance(x1_idx, xr.Dataset):
            prediction_xr = x1_idx[var]
        else:
            prediction_xr = x1_idx

    dim_tuple: tuple[str, ...]
    if dim is None:
        dim_tuple = tuple(str(d) for d in prediction_xr.dims)
    elif isinstance(dim, str):
        dim_tuple = (dim,)
    else:
        dim_tuple = dim

    # Detect if dim dimensions present in prediction
    pred_dims = list(prediction_xr.dims)
    for dname in dim_tuple:
        if dname not in pred_dims:
            raise ValueError(
                f"Error; dim dimension '{dname}' not found in dims {pred_dims}. "
                f"Expected something like 'time', 'member', etc."
            )

    # Detect if ensemble dim present in prediction but not target, and expand
    # target to match using expand_dims + broadcast
    extra_member_dim: str | None = None
    if (
        member_name is not None
        and member_name in prediction_xr.dims
        and member_name not in target_xr.dims
    ):
        extra_member_dim = member_name
        if emean:
            # Compute ensemble mean over member_name dim
            prediction_xr = prediction_xr.mean(dim=member_name)
            extra_member_dim = None
            pred_dims = list(prediction_xr.dims)

    if extra_member_dim is not None:
        target_xr = target_xr.expand_dims(
            {extra_member_dim: prediction_xr[extra_member_dim]}
        )
        target_xr = target_xr.broadcast_like(prediction_xr)

    # Use .shape (not .values.shape): .values forces a full compute of
    # dask-backed arrays, gathered onto a single worker.
    if target_xr.shape != prediction_xr.shape:
        raise ValueError(
            f"Error: Shape mismatch: Target ({target_xr.shape}), "
            f"Prediction ({prediction_xr.shape}). "
            f"Specify member_name if ensemble prediction."
        )

    # Identify output dimensions i.e. those not in dim dimensions
    output_dims = [d for d in pred_dims if d not in dim_tuple]

    # --- Dask-backed inputs: compute chunk-wise, never gather whole arrays ---
    if target_xr.chunks is not None or prediction_xr.chunks is not None:
        return _calc_pdf_metric_xr_dask(
            target_xr,
            prediction_xr,
            var=var,
            dim_tuple=dim_tuple,
            output_dims=output_dims,
            bins_arr=bins_arr,
            nbins=nbins,
            bin_target_only=bin_target_only,
            printBins=printBins,
            typedistance=typedistance,
            min_freq=min_freq,
        )

    # --- Special case: output_dims empty, ---
    #  e.g. if prediction dims just [member, time]
    #  => compute metric over all data
    if not output_dims:
        dist_out = calc_pdf_metric_nparray(
            target_xr.values,
            prediction_xr.values,
            axis=None,
            bins_arr=bins_arr,
            nbins=nbins,
            bin_target_only=bin_target_only,
            typedistance=typedistance,
            printBins=printBins,
            min_freq=min_freq,
        )

        return xr.Dataset({var: dist_out})

    # Transpose to ensure dim dims come first, output_dims last e.g. spatial dims:
    # e.g. [member, time, lat, lon]
    ordered_dims = list(dim_tuple) + output_dims
    target_xr = target_xr.transpose(*ordered_dims)
    prediction_xr = prediction_xr.transpose(*ordered_dims)

    # Flatten all dim dims into a single axis so can compute over 0th dim
    dimover_shape = target_xr.shape[0 : len(dim_tuple)]  # e.g. [member, time]
    output_shape = target_xr.shape[len(dim_tuple) :]  # e.g. [lat, lon]
    n_total = int(np.prod(dimover_shape))

    target_flat = target_xr.values.reshape(n_total, *output_shape)
    prediction_flat = prediction_xr.values.reshape(n_total, *output_shape)

    dist_out = calc_pdf_metric_nparray(
        target_flat,
        prediction_flat,
        axis=0,
        bins_arr=bins_arr,
        nbins=nbins,
        bin_target_only=bin_target_only,
        typedistance=typedistance,
        printBins=printBins,
        min_freq=min_freq,
    )

    dist_out_xr = xr.Dataset({var: (output_dims, dist_out)})

    _restore_output_coords(dist_out_xr, prediction_xr, output_dims)

    return dist_out_xr


def _calc_pdf_metric_xr_dask(
    target_xr: xr.DataArray,
    prediction_xr: xr.DataArray,
    var: str,
    dim_tuple: tuple[str, ...],
    output_dims: list[Hashable],
    bins_arr: np.ndarray | None,
    nbins: int,
    bin_target_only: bool,
    printBins: bool,
    typedistance: str,
    min_freq: int,
) -> xr.Dataset:
    """
    Dask-aware path of calc_pdf_metric_xr: never gathers the full arrays.

    - Bins (if not given) are computed once from global min/max, exactly as
      calc_pdf_metric_nparray would, so results match the in-memory path.
    - output_dims non-empty: metric computed block-wise over output_dims chunks
      with the dim_tuple dims held in a single chunk (lazy result).
    - output_dims empty: histogram counts accumulated chunk-wise with
      dask.array.histogram. Only 'wd' (exact Wasserstein over all values)
      needs the full data in memory and falls back to loading it.
    """
    import dask
    import dask.array as dsa

    t_data = dsa.asarray(target_xr.data)
    p_data = dsa.asarray(prediction_xr.data)

    if not isinstance(bins_arr, np.ndarray):
        bins_arr = None

    # Global bins: same rule as calc_pdf_metric_nparray, computed once
    if bins_arr is None and typedistance != "wd":
        if nbins < 1:
            raise ValueError(f"Error: nbins not a positive integer: {nbins}")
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
        bins_arr = np.linspace(arr_min, arr_max, int(nbins) + 1)

    if printBins and bins_arr is not None:
        print(f"edges: {bins_arr[0]}, {bins_arr[1]},... {bins_arr[-1]}")
        print(f"nbins: {len(bins_arr)-1}")

    # --- Metric over all data flattened ---
    if not output_dims:
        if typedistance == "wd":
            warnings.warn(
                "typedistance='wd' over all dims needs all data in memory; "
                "use 'wdh' for large dask-backed datasets.",
                stacklevel=3,
            )
            dist_out = float(
                scipy_wasserstein_distance(
                    np.asarray(t_data.compute()).ravel(),
                    np.asarray(p_data.compute()).ravel(),
                )
            )
        else:
            pfreq, _ = dsa.histogram(t_data, bins=bins_arr)
            qfreq, _ = dsa.histogram(p_data, bins=bins_arr)
            pfreq, qfreq = dask.compute(pfreq, qfreq)
            assert bins_arr is not None  # always set above when typedistance != "wd"
            dist_out = _pdf_metric_from_counts(
                pfreq, qfreq, bins_arr, typedistance, min_freq
            )
        return xr.Dataset({var: dist_out})

    # --- Metric per point of output_dims, block-wise ---
    # dim_tuple dims in one chunk; output dims re-chunked to sensible sizes
    chunk_spec: dict[Hashable, Any] = {d: -1 for d in dim_tuple}
    chunk_spec.update({d: "auto" for d in output_dims})
    target_xr = target_xr.chunk(chunk_spec)
    prediction_xr = prediction_xr.chunk(chunk_spec)

    n_core = len(dim_tuple)

    def _block(a0: np.ndarray, a1: np.ndarray) -> np.ndarray:
        # apply_ufunc puts core dims last: move them first and flatten
        src = list(range(a0.ndim - n_core, a0.ndim))
        dst = list(range(n_core))
        a0 = np.moveaxis(a0, src, dst)
        a1 = np.moveaxis(a1, src, dst)
        out_shape = a0.shape[n_core:]
        n_total = int(np.prod(a0.shape[:n_core]))
        res = calc_pdf_metric_nparray(
            a0.reshape(n_total, *out_shape),
            a1.reshape(n_total, *out_shape),
            axis=0,
            bins_arr=bins_arr,
            nbins=nbins,
            bin_target_only=bin_target_only,
            typedistance=typedistance,
            printBins=False,
            min_freq=min_freq,
        )
        return np.asarray(res, dtype=float).reshape(out_shape)

    result = xr.apply_ufunc(
        _block,
        target_xr,
        prediction_xr,
        input_core_dims=[list(dim_tuple), list(dim_tuple)],
        output_core_dims=[[]],
        dask="parallelized",
        output_dtypes=[float],
    ).transpose(*output_dims)

    dist_out_xr = xr.Dataset({var: (output_dims, result.data)})

    _restore_output_coords(dist_out_xr, prediction_xr, output_dims)

    return dist_out_xr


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

    if index_fn is None:
        target_xr = filter_by_monthseason(x0, season)[var]
        prediction_xr = filter_by_monthseason(x1, season)[var]
    else:
        call_kwargs = dict(index_kwargs)
        if season is not None and "season" not in call_kwargs:
            call_kwargs["season"] = season
        if var is not None and "var" not in call_kwargs:
            call_kwargs["var"] = var

        x0_idx = index_fn(x0, **call_kwargs)
        x1_idx = index_fn(x1, **call_kwargs)

        if isinstance(x0_idx, xr.Dataset):
            target_xr = x0_idx[var]
        else:
            target_xr = x0_idx

        if isinstance(x1_idx, xr.Dataset):
            prediction_xr = x1_idx[var]
        else:
            prediction_xr = x1_idx

    if not isinstance(bins_arr, np.ndarray):
        bins_arr = None
    if bins_arr is None and nbins < 1:
        raise ValueError(f"Error: nbins not a positive integer: {nbins}")

    if target_xr.chunks is not None or prediction_xr.chunks is not None:
        # Dask-backed: never gather the full arrays (.values would collect
        # everything onto one worker). Min/max and histogram counts are
        # reduced chunk-wise instead.
        import dask
        import dask.array as dsa

        t_data = dsa.asarray(target_xr.data)
        p_data = dsa.asarray(prediction_xr.data)

        if bins_arr is None:
            if bin_target_only:
                # Fit bins to target truth only so same for all prediction model comparisons
                arr_min, arr_max = dask.compute(np.nanmin(t_data), np.nanmax(t_data))
            else:
                # Fit bins to target truth and prediction so entire distributions are captured
                t_min, t_max, p_min, p_max = dask.compute(
                    np.nanmin(t_data),
                    np.nanmax(t_data),
                    np.nanmin(p_data),
                    np.nanmax(p_data),
                )
                arr_min, arr_max = min(t_min, p_min), max(t_max, p_max)
            bins_arr = np.linspace(arr_min, arr_max, int(nbins) + 1)

        pfreq, _ = dsa.histogram(t_data, bins=bins_arr)
        qfreq, _ = dsa.histogram(p_data, bins=bins_arr)
        pfreq, qfreq = dask.compute(pfreq, qfreq)

        # Same as np.histogram(..., density=True)
        db = np.array(np.diff(bins_arr), float)
        phist = pfreq / db / pfreq.sum()
        qhist = qfreq / db / qfreq.sum()
        pedge = bins_arr
    else:
        arr0 = target_xr.values.flatten()
        arr1 = prediction_xr.values.flatten()

        if bins_arr is None:
            nbins = int(nbins)
            if bin_target_only:
                # Fit bins to target truth only so same for all prediction model comparisons
                arr_min = np.nanmin(arr0)
                arr_max = np.nanmax(arr0)
            else:
                # Fit bins to target truth and prediction so entire distributions are captured
                arr_min = np.array([np.nanmin(arr0), np.nanmin(arr1)]).min()
                arr_max = np.array([np.nanmax(arr0), np.nanmax(arr1)]).max()
            bins_arr = np.linspace(arr_min, arr_max, nbins + 1)

        phist, pedge = np.histogram(arr0, bins=bins_arr, density=True)
        qhist, _ = np.histogram(arr1, bins=bins_arr, density=True)

    phist_ds = xr.Dataset({var: ("bins", np.append(phist, np.nan))})
    qhist_ds = xr.Dataset({var: ("bins", np.append(qhist, np.nan))})
    edge_ds = xr.Dataset({var: ("bins", pedge)})

    return phist_ds, qhist_ds, edge_ds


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
        i.e. ignores pairs i=j on diagonal.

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
        raise ValueError("Error: can't handle x1 with more than one extra dim than x0")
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

    nmembers = x1_da[member_dim].size
    if nmembers < 2:
        fair_est = False

    # Accuracy
    accuracy = abs(x1_da - x0_da).mean(member_dim)
    # Spread
    pred_i = x1_da
    pred_j = x1_da.rename({member_dim: member_dim + "_2"})
    spread = abs(pred_i - pred_j).mean([member_dim, member_dim + "_2"])
    if fair_est:
        spread = spread * (nmembers / (nmembers - 1))

    crps_da = accuracy - 0.5 * spread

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
            doy = x["time"].dt.dayofyear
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
        raise ValueError("Error: can't handle x1 with more than one extra dim than x0")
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

    spread_skill_ratio = mean_spread / rmserror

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


# SPDX-FileCopyrightText: 2026 Klima consulting
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 2.
def compute_sal_xr(
    prediction_xr,
    target_xr,
    var,
    eThreshFix=None,
    eThreshPrFix=None,
    thr_quantile=None,
    thr_factor=None,
    minFac=None,
    minsize=0,
    structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int),
    lat_name="lat",
    lon_name="lon",
    member_name=None,
):
    """
    Compute SAL score wrt given threhold(s)
    Based on Wernli et al., 2008 and 2009
    https://journals.ametsoc.org/view/journals/mwre/136/11/2008mwr2415.1.xml
    https://journals.ametsoc.org/view/journals/wefo/24/6/2009waf2222271_1.xml

    *Assumes input fields are non-negative like precipitation. May behave
    unexpectedly if negative values exist.

    Extended to allow the use of:
    - fixed thresholds independent of input data
    - different minimum object size thresholds
    - different structure for neighbour definitions
    **If prediction_xr is an ensemble, member_name must be specified to
    match the name of the member dimensions and lat_name and lon_name
    must also be correctly specified

    Copyright (c) 2026 Klima consulting
    License: MIT (see THIRD_PARTY_NOTICES.md)

    Parameters:
    -----------
    prediction_xr : xr.DataArray
        Prediction field data. Must contain 'lat' and 'lon' dimensions,
        plus any number of leading dimensions (e.g. [time, lat, lon] or
        [time, member, lat, lon]).
    target_xr : xr.DataArray
        Target field data, same shape as prediction_xr but without
        ensemble dimension.
    var : str
        Variable name to analyse.
    eThreshFix : float | None
        Fixed threshold to be used to define event (same units as target)
        If eThreshFix value given, this overrides quantile based options
    eThreshPrFix : float | None
        Fixed threshold to be used to define event (same units as target)
        If None, uses eThreshFix.
    thr_quantile : float | None
        Quantile value in [0.0, 1.0] used to compute threshold to define
        event, as Wernli et al. 2009 (they use thr_quantile=0.95)
    thr_factor : float | None
        Factor to reduce the quantile by, as Wernli et al. 2008 & 2009
        (they use thr_factor=1/15)
    minFac : float | str | None
        Option to mask data less than threshold=minFac before computing
        quantile, as Wernli et al. 2009 (they use 0.1 mm for precip)
        Special case: minFac='min' implies use min value of field,
        chosen to align with option in pysteps.
    minsize : int = 0
        Option to ignore options with size (no. grid points) < minsize
    structure : numpy.ndarray, dtype=int, shape [3, 3]
        This array defines what are classed as neighbouring grid points.
        2 Options:
        np.array([[0, 1, 0],[1, 1, 1],[0, 1, 0]], dtype=int) # Orthogonal-
         only (default)
        np.ones((3, 3), dtype=int) # Orthogonal and diagonal
    lat_name : str
        Define name of latitude dimension e.g. 'lat' or 'y'
    lon_name : str
        Define name of longitude dimension e.g. 'lon' or 'x'
    member_name : str | None
        Define name of member dimension (ensemble prediction) e.g.
        'member' or 'realization'

    Returns:
    --------
    Tuple of xr.Dataset
        Arrays of SAL score elements for input target and prediction field pairs
        (np.nan if no objects found). Has the same leading dimensions as
        the input arrays, e.g. [time] or [time, member].
        (structure, amplitude, location, location_1, location_2,
        number of objects found in target field,
        number of objects found in prediction field)

    See Also
    --------

    scipy.ndimage.label :
    Identify objects using sp.ndimage.label
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html

    Method checked against pysteps
    https://pysteps.readthedocs.io/en/stable/
    Using default pysteps parameters, compute_sal() has identical results
    except:
    - pysteps rejects objects that are within 10 pixels of another object
      (distance between location of peaks),
      i.e. doesn't appear to merge such objects as expected?
    - compute_sal keeps objects as separate, regardless of proximity

    """

    # Validate spatial dim names exist in the input
    for name, xr_obj in [
        (lat_name, target_xr),
        (lon_name, target_xr),
        (lat_name, prediction_xr),
        (lon_name, prediction_xr),
    ]:
        if name not in xr_obj.dims:
            raise ValueError(
                f"Spatial dimension '{name}' not found in dims {list(xr_obj.dims)}. "
                f"Use lat_name/lon_name to specify the correct dimension names."
            )

    spatial_dims = {lat_name, lon_name}

    # Detect if ensemble dim present in prediction but not target, and expand
    # target to match using expand_dims + broadcast
    extra_member_dim = None
    if member_name in prediction_xr.dims and member_name not in target_xr.dims:
        extra_member_dim = member_name

    if extra_member_dim is not None:
        target_xr = target_xr.expand_dims(
            {extra_member_dim: prediction_xr[extra_member_dim]}
        )
        target_xr = target_xr.broadcast_like(prediction_xr)

    # Ensure the dimensions are in the same order
    target_xr = target_xr.transpose(..., *prediction_xr.dims, missing_dims="ignore")
    if target_xr.shape != prediction_xr.shape:
        raise ValueError(
            f"Shape mismatch: Target ({target_xr.shape}), "
            f"Prediction ({prediction_xr.shape})"
        )

    # Identify spatial vs leading dimensions
    all_dims = list(prediction_xr.dims)
    leading_dims = [d for d in all_dims if d not in spatial_dims]

    # Transpose to ensure leading dims come first, spatial dims last:
    # [...leading, lat_name, lon_name]
    ordered_dims = leading_dims + [lat_name, lon_name]
    target_xr = target_xr.transpose(*ordered_dims)
    prediction_xr = prediction_xr.transpose(*ordered_dims)

    # Check for negative values, ignoring missing data (NaN). An all-NaN
    # field gives a NaN minimum, and NaN < 0 is False, so it is not flagged.
    if bool(target_xr.min(skipna=True) < 0) or bool(prediction_xr.min(skipna=True) < 0):
        print("WARNING: input fields contain negative values. SAL score function ")
        print("assumes non-negative values, so may behave unexpectedly.")

    # SAL is computed per 2-D field, so each dask chunk must hold whole
    # (lat, lon) fields, with the leading dims split into small blocks.
    # This lets dask stream through the leading dims instead of loading
    # everything into memory at once.
    if prediction_xr.chunks is not None or target_xr.chunks is not None:
        chunks = _whole_field_chunks(prediction_xr, leading_dims, lat_name, lon_name)
        prediction_xr = prediction_xr.chunk(chunks)
        target_xr = target_xr.chunk(chunks)

    spatial_core = [lat_name, lon_name]
    sal_das = xr.apply_ufunc(
        _sal_fields,
        prediction_xr,
        target_xr,
        input_core_dims=[spatial_core, spatial_core],
        output_core_dims=[[]] * len(_SAL_FIELDS),
        kwargs=dict(
            eThreshFix=eThreshFix,
            eThreshPrFix=eThreshPrFix,
            thr_factor=thr_factor,
            thr_quantile=thr_quantile,
            minFac=minFac,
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


# SPDX-FileCopyrightText: 2026 Klima consulting
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 2.
def compute_sal(
    prediction: np.ndarray,
    target: np.ndarray,
    eThreshFix: float | None = None,
    eThreshPrFix: float | None = None,
    thr_quantile: float | None = None,
    thr_factor: float | None = None,
    minFac: float | str | None = None,
    minsize: int = 0,
    structure: np.ndarray = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int),
    printThresh: bool = False,
) -> tuple[xr.Dataset, xr.Dataset | None, xr.Dataset | None]:
    """
    Compute SAL score wrt given threhold(s)
    Based on Wernli et al., 2008 and 2009
    https://journals.ametsoc.org/view/journals/mwre/136/11/2008mwr2415.1.xml
    https://journals.ametsoc.org/view/journals/wefo/24/6/2009waf2222271_1.xml

    *Assumes input fields are non-negative like precipitation. May behave
    unexpectedly if negative values exist.

    Extended to allow the use of:
    - fixed thresholds independent of input data
    - different minimum object size thresholds
    - different structure for neighbour definitions

    Copyright (c) 2026 Klima consulting
    License: MIT (see THIRD_PARTY_NOTICES.md)

    Parameters:
    -----------
    prediction : numpy.ndarray
        Prediction field data as 2d [lat, lon] array
    target : numpy.ndarray
        Target field data, same shape as prediction
    eThreshFix : float | None
        Fixed threshold to be used to define event (same units as target)
        If eThreshFix value given, this overrides quantile based options
    eThreshPrFix : float | None
        Fixed threshold to be used to define event (same units as target)
        If None, uses eThreshFix.
    thr_quantile : float | None
        Quantile value in [0.0, 1.0] used to compute threshold to define
        event, as Wernli et al. 2009 (they use thr_quantile=0.95)
    thr_factor : float | None
        Factor to reduce the quantile by, as Wernli et al. 2008 & 2009
        (they use thr_factor=1/15)
    minFac : float | str | None
        Option to mask data less than threshold=minFac before computing
        quantile, as Wernli et al. 2009 (they use 0.1 mm for precip)
        Special case: minFac='min' implies use min value of field,
        chosen to align with option in pysteps.
    minsize : int = 0
        Option to ignore options with size (no. grid points) < minsize
    structure : numpy.ndarray, dtype=int, shape [3, 3]
        This array defines what are classed as neighbouring grid points.
        2 Options:
        np.array([[0, 1, 0],[1, 1, 1],[0, 1, 0]], dtype=int) # Orthogonal-
         only (default)
        np.ones((3, 3), dtype=int) # Orthogonal and diagonal
    printThresh : boolean
        If True: print thresholds used

    Returns:
    --------
    xr.Dataset
        SAL scores for single input target and prediction field pair
        (np.nan if no objects found)
        .sal_s = structure
        .sal_a = amplitude
        .sal_l = location
        .sal_l1 = location_1
        .sal_l2 = location_2
        .sal_targ_num = number of objects found in target field
        .sal_pred_num = number of objects found in prediction field
    xr.Dataset | None
        Object information for target (None if no objects found)
        .obj_com_lat : object centre of mass lat. (units: no. grid boxes)
        .obj_com_lon : object centre of mass lon. (units: no. grid boxes)
        .obj_max : object max value
        .obj_size : object size (no grid points)
        .obj_labeled_array : object field, integer labels (shape==target)
        Sub-select single objects:
            pred_object_xarray.sel(object_num=6).obj_max
    xr.Dataset | None
        Object information for prediction (as for target)

    See Also
    --------

    scipy.ndimage.label :
    Identify objects using sp.ndimage.label
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html

    Method checked against pysteps
    https://pysteps.readthedocs.io/en/stable/
    Using default pysteps parameters, compute_sal() has identical results
    except:
    - pysteps rejects objects that are within 10 pixels of another object
      (distance between location of peaks),
      i.e. doesn't appear to merge such objects as expected?
    - compute_sal keeps objects as separate, regardless of proximity

    Examples
    --------

    Example to sub-select single objects:
    >>> sal, targ, pred = compute_sal(target, prediction)
    >>> pred.sel(object_num=1).obj_max

    """

    if target.shape != prediction.shape:
        raise ValueError(
            f"Shape mismatch: target ({target.shape}, prediction {prediction.shape})"
        )

    # Code assumes that minsize is an integer so check (and convert)
    if minsize is None:
        minsize = 0
    if isinstance(minsize, float):
        minsize = int(minsize)

    # If fixed target threshold defined, default to using this
    if eThreshFix is not None:
        # Use fixed thresholds
        eThresh = eThreshFix
        if eThreshPrFix is None:
            eThreshPr = eThresh
        if eThreshPrFix is not None:
            eThreshPr = eThreshPrFix

    # If no fixed target threshold defined, use quantile based thresholds
    # Set default values if not supplied
    if eThreshFix is None:
        if thr_quantile is None:
            thr_quantile = 0.95
        if thr_factor is None:
            thr_factor = 1 / 15.0

        # Compute quantile-based thresholds from input data,
        # with option to first mask out very small values
        # (a NaN threshold, e.g. from an all-zero field, yields no objects)
        if isinstance(minFac, (int, float)):
            eThresh = thr_factor * _nanquantile_or_nan(
                target[target > minFac], thr_quantile
            )
            eThreshPr = thr_factor * _nanquantile_or_nan(
                prediction[prediction > minFac], thr_quantile
            )
        if isinstance(minFac, str):
            if minFac == "min":
                eThresh = thr_factor * _nanquantile_or_nan(
                    target[target > _nanmin_or_nan(target)], thr_quantile
                )
                eThreshPr = thr_factor * _nanquantile_or_nan(
                    prediction[prediction > _nanmin_or_nan(prediction)], thr_quantile
                )
            else:
                minFac = None
        if minFac is None:
            eThresh = thr_factor * _nanquantile_or_nan(target, thr_quantile)
            eThreshPr = thr_factor * _nanquantile_or_nan(prediction, thr_quantile)

    if printThresh is True:
        print(f"eThresh={eThresh:.3f}")
        print(f"eThreshPr={eThreshPr:.3f}")

    # Setup empty xarray dataset for the case where no objects are found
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

    # If all data below event thresholds, then no objects can be found
    targ_max = _nanmax_or_nan(target)
    pred_max = _nanmax_or_nan(prediction)
    if targ_max <= eThresh or pred_max <= eThreshPr:
        print("No Objects Found: Event thresholds too large")
        return no_object_xr, None, None

    targ_masked: np.ndarray = (target > eThresh) & np.isfinite(target)
    targ_labeled_array, targ_num_features = sp.ndimage.label(
        targ_masked, structure=structure
    )

    pred_masked: np.ndarray = (prediction > eThreshPr) & np.isfinite(prediction)
    pred_labeled_array, pred_num_features = sp.ndimage.label(
        pred_masked, structure=structure
    )

    # No objects in a field (e.g. all-zero or all-NaN field, or a NaN
    # threshold derived from one): SAL is undefined
    if targ_num_features == 0 or pred_num_features == 0:
        print("No Objects Found: no values above event thresholds")
        return no_object_xr, None, None

    # Compute size of objects (no. grid points)
    targSize = _object_sizes(targ_labeled_array, targ_num_features)
    predSize = _object_sizes(pred_labeled_array, pred_num_features)

    # If all objects below size thresholds, then no objects can be found
    if targSize.max() < minsize or predSize.max() < minsize:
        print("No Objects Found: Objects too small")
        return no_object_xr, None, None

    # Option to discard objects if too small and then renumber
    # - assumes minsize is an integer
    if minsize > 1 and targSize.min() < minsize:
        targ_labeled_array, targ_num_features = _drop_small_objects(
            targ_labeled_array, targSize, minsize
        )
        targSize = _object_sizes(targ_labeled_array, targ_num_features)
    if minsize > 1 and predSize.min() < minsize:
        pred_labeled_array, pred_num_features = _drop_small_objects(
            pred_labeled_array, predSize, minsize
        )
        predSize = _object_sizes(pred_labeled_array, pred_num_features)

    # Compute SAL score (as Wernli et al, 2008)

    # ----------------------------
    # - Amplitude
    #   Measure of total over whole domain
    sal_amplitude = 2.0 * (np.nanmean(prediction) - np.nanmean(target))
    sal_amplitude = sal_amplitude / (np.nanmean(prediction) + np.nanmean(target))

    # ----------------------------
    # - Location
    #   Measure of location of objects wrt whole domain
    # - based on centre of mass of fields and objects
    # scipy.ndimage.center_of_mass
    # docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.center_of_mass.html

    # --- location 1 based on centre of mass of total fields
    # taken from pysteps
    # Normalised difference of target and prediction centres of mass
    # - distances computed in number of grid points
    # - assumes small region so actual distances roughly equal?
    # centre_of_mass() assumes data non-negative and non-missing
    max_d = np.sqrt(target.shape[0] ** 2 + target.shape[1] ** 2)
    targ_weights = np.nan_to_num(target - np.nanmin(target), nan=0)
    targCoM = sp.ndimage.center_of_mass(targ_weights)
    pred_weights = np.nan_to_num(prediction - np.nanmin(prediction), nan=0)
    predCoM = sp.ndimage.center_of_mass(pred_weights)
    diffCoM = np.sqrt((predCoM[1] - targCoM[1]) ** 2 + (predCoM[0] - targCoM[0]) ** 2)
    Loc1 = np.abs(diffCoM) / max_d

    # --- location 2 based on centre of mass of individual objects
    # - Compute total sum of values per object (sum of all grid points) [Rn]
    # - Compute centre of mass of each object and distance from centre of
    #   its total field (each in one pass over the field for all objects)
    targ_index = np.arange(1, targ_num_features + 1)
    pred_index = np.arange(1, pred_num_features + 1)
    targTotal = sp.ndimage.sum_labels(target, targ_labeled_array, targ_index)
    predTotal = sp.ndimage.sum_labels(prediction, pred_labeled_array, pred_index)

    targ_obj_CoM = _object_centres_of_mass(targ_weights, targ_labeled_array, targ_index)
    pred_obj_CoM = _object_centres_of_mass(pred_weights, pred_labeled_array, pred_index)
    targ_distCoM = np.hypot(
        targ_obj_CoM[:, 1] - targCoM[1], targ_obj_CoM[:, 0] - targCoM[0]
    )
    pred_distCoM = np.hypot(
        pred_obj_CoM[:, 1] - predCoM[1], pred_obj_CoM[:, 0] - predCoM[0]
    )

    # Compute weighted average distance of each object from centre of its total field [r]
    targ_wadistCoM = (targTotal * np.abs(targ_distCoM)).sum() / targTotal.sum()
    pred_wadistCoM = (predTotal * np.abs(pred_distCoM)).sum() / predTotal.sum()

    Loc2 = 2 * np.abs(pred_wadistCoM - targ_wadistCoM) / max_d

    sal_location = Loc1 + Loc2

    # ----------------------------
    # - Structure
    #   Measure of relative 'volume' in objects

    # - Compute max value in each object
    targMax = _object_maxima(target, targ_labeled_array, targ_num_features)
    predMax = _object_maxima(prediction, pred_labeled_array, pred_num_features)

    targVOL = targTotal / targMax
    predVOL = predTotal / predMax

    targ_waVOL = (targTotal * targVOL).sum() / targTotal.sum()
    pred_waVOL = (predTotal * predVOL).sum() / predTotal.sum()

    sal_structure = 2 * (pred_waVOL - targ_waVOL) / (pred_waVOL + targ_waVOL)

    # ----------------------------

    sal_xarray = xr.Dataset(
        {
            "sal_s": sal_structure,
            "sal_a": sal_amplitude,
            "sal_l": sal_location,
            "sal_l1": Loc1,
            "sal_l2": Loc2,
            "sal_targ_num": targ_num_features,
            "sal_pred_num": pred_num_features,
        }
    )

    targ_com_array = targ_obj_CoM
    pred_com_array = pred_obj_CoM

    targ_object_xarray = xr.Dataset(
        {
            "obj_com_lat": ("object_num", targ_com_array[:, 0]),
            "obj_com_lon": ("object_num", targ_com_array[:, 1]),
            "obj_max": ("object_num", targMax),
            "obj_size": ("object_num", targSize),
            "obj_labeled_array": (["lat", "lon"], targ_labeled_array),
        }
    )

    pred_object_xarray = xr.Dataset(
        {
            "obj_com_lat": ("object_num", pred_com_array[:, 0]),
            "obj_com_lon": ("object_num", pred_com_array[:, 1]),
            "obj_max": ("object_num", predMax),
            "obj_size": ("object_num", predSize),
            "obj_labeled_array": (["lat", "lon"], pred_labeled_array),
        }
    )

    return sal_xarray, targ_object_xarray, pred_object_xarray


# SPDX-FileCopyrightText: 2026 Klima consulting
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 2.
def make_mask(input, eThresh, relation="gt"):
    """
    Convert input array into a boolean mask based on threshold eThresh and relation.

    Parameters
    ----------
    input : numpy.ndarray | xr.DataArray
        Array of floats
    eThresh : float | numpy.ndarray | xr.DataArray
        Event threshold to define binary event
        If an array, this should match shape and type of input,
        or follow numpy broadcasting rules.
    relation : str
        Relationship of event to threshold: 'gt', 'ge', 'lt', 'le', 'eq', 'ne'

    Return
    -----------
    numpy.ndarray | xr.DataArray
        Boolean version of input, same format.

    Copyright (c) 2026 Klima consulting
    License: MIT (see THIRD_PARTY_NOTICES.md)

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

    return comparison_map[relation](input, eThresh) & np.isfinite(input)


# SPDX-FileCopyrightText: 2026 Klima consulting
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 2.
def _sfss2D_fields(prediction, target, eThresh, relation="gt", window=1):
    """
    SFSS of each 2-D field in numpy arrays shaped [..., lat, lon].

    Core of :func:`compute_sfss2D_xr`, applied blockwise. Returns an array of
    the leading shape [...] (a scalar for a single 2-D field).
    """
    axes = (-2, -1)
    # Binary event fields [0, 1]; non-finite points count as non-events
    prediction_bin = make_mask(prediction, eThresh, relation=relation).astype(float)
    target_bin = make_mask(target, eThresh, relation=relation).astype(float)

    # Generate fractions: for each point, compute fraction of surrounding points
    # within given length scale (window) that have event (value = 1)
    # e.g. use smoothing fn so Xij becomes the average of all values in surrounding square window
    # For values at edge, this fills empty part of window with zeros
    prediction_frac = sp.ndimage.uniform_filter(
        prediction_bin, size=window, axes=axes, mode="constant", cval=0.0
    )
    target_frac = sp.ndimage.uniform_filter(
        target_bin, size=window, axes=axes, mode="constant", cval=0.0
    )

    # Compute MSE between 2 fields
    mse = ((prediction_frac - target_frac) ** 2).mean(axis=axes)

    # Compute MSE reference <= worst (largest) possible MSE (assumes completely unaligned fields)
    mse_ref = (prediction_frac**2).mean(axis=axes) + (target_frac**2).mean(axis=axes)

    # Compute SFFS, nan where the reference is 0 (no events in either field)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(mse_ref != 0, 1.0 - mse / mse_ref, np.nan)


# SPDX-FileCopyrightText: 2026 Klima consulting
# SPDX-License-Identifier: MIT
# Third-party code (modified); see THIRD_PARTY_NOTICES.md, section 2.
def compute_sfss2D_xr(
    prediction,
    target,
    var,
    eThresh,
    relation="gt",
    window=1,
    lat_name="lat",
    lon_name="lon",
    member_name=None,
):
    """
    Spatial Fractional Skill Score
    Threshold based binary fields [0, 1] = [none-event, event]
    Compute for each 2d image separately e.g. for each timestep
    ***Assumes SFSS computed on 2d fields defined by lat_name and lon_name dimensions***
    e.g. [ time, lat, lon ] => compute for lat/lon fields at each timestep.

    Roberts, N. M., & Lean, H. W. (2008). Scale-Selective Verification of
    Rainfall Accumulations from High-Resolution Forecasts of Convective
    Events, https://doi.org/10.1175/2007MWR2123.1

    Copyright (c) 2026 Klima consulting
    License: MIT (see THIRD_PARTY_NOTICES.md)

    Parameters
    ----------
    prediction : xr.DataArray
        N-dimensional array Prediction (same shape as target)
        ***Assumes spatial dimensions are final 2 in array***
        e.g. [time, member, lat, lon]
    target : xr.DataArray
        N-dimensional array Target (same shape as prediction)
    var : str
        Variable name to analyse.
    eThresh : float
        Event Threshold to define binary event
    relation : str, default 'gt'
        Relationship of event to threshold: 'gt', 'ge', 'lt', 'le', 'eq', 'ne'
    window : int
        Size of square window for allowed neighbours, centred on point;
        window=1 reduces to a pointwise comparison.
    lat_name : str
        Define name of latitude dimension e.g. 'lat' or 'y'
    lon_name : str
        Define name of longitude dimension e.g. 'lon' or 'x'
    member_name : str | None
        Define name of member dimension (ensemble prediction) e.g.
        'member' or 'realization'

    Return
    ------
    xr.Dataset
        Array of SFSS, same format as input target

    """

    # Check input array types
    if not isinstance(target, xr.DataArray) and not isinstance(
        prediction, xr.DataArray
    ):
        raise ValueError(
            f"input type error, expected xr.DataArray but got: T {type(target)}, P {type(prediction)}"
        )

    # Validate spatial dim names exist in the input
    for name, xr_obj in [
        (lat_name, target),
        (lon_name, target),
        (lat_name, prediction),
        (lon_name, prediction),
    ]:
        if name not in xr_obj.dims:
            raise ValueError(
                f"Spatial dimension '{name}' not found in dims {list(xr_obj.dims)}. "
                f"Use lat_name/lon_name to specify the correct dimension names."
            )

    spatial_dims = {lat_name, lon_name}

    # Detect if ensemble dim present in prediction but not target, and expand
    # target to match using expand_dims + broadcast
    extra_member_dim = None
    if member_name in prediction.dims and member_name not in target.dims:
        extra_member_dim = member_name

    if extra_member_dim is not None:
        target = target.expand_dims({extra_member_dim: prediction[extra_member_dim]})
        target = target.broadcast_like(prediction)

    # Ensure the dimensions are in the same order
    target = target.transpose(..., *prediction.dims, missing_dims="ignore")
    if target.shape != prediction.shape:
        raise ValueError(
            f"Shape mismatch: Target ({target.shape}), "
            f"Prediction ({prediction.shape})"
        )

    # Identify spatial vs leading dimensions
    all_dims = list(prediction.dims)
    leading_dims = [d for d in all_dims if d not in spatial_dims]

    # Create the transpose order so lat and lon are last
    ordered_dims = leading_dims + [lat_name, lon_name]

    # Transpose both arrays
    prediction = prediction.transpose(*ordered_dims)
    target = target.transpose(*ordered_dims)

    # The score is computed per 2-D field, so each dask chunk must hold whole
    # (lat, lon) fields, with the leading dims split into small blocks.
    # This lets dask stream through the leading dims instead of loading
    # everything into memory at once.
    if prediction.chunks is not None or target.chunks is not None:
        chunks = _whole_field_chunks(prediction, leading_dims, lat_name, lon_name)
        prediction = prediction.chunk(chunks)
        target = target.chunk(chunks)

    sfss_out = xr.apply_ufunc(
        _sfss2D_fields,
        prediction,
        target,
        input_core_dims=[[lat_name, lon_name], [lat_name, lon_name]],
        output_core_dims=[[]],
        kwargs={"eThresh": eThresh, "relation": relation, "window": window},
        dask="parallelized",
        output_dtypes=[np.float64],
    )

    sfss_xr = xr.Dataset({var: sfss_out})

    return sfss_xr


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
    printBins: bool = False,
    min_freq: int = 10,
    max_chunk_bins: int = 20_000_000,
    max_chunk_values: int = 20_000_000,
) -> np.ndarray | float:
    """
    Calculate bivariate (joint) distribution comparison metrics between two
    pairs of N-dimensional numpy arrays.

    Builds 2D histograms of (x, y) for target and prediction, then computes the
    requested distance or similarity metric between the joint distributions.
    Bivariate analogue of calc_pdf_metric_nparray.

    Parameters
    ----------
    arr0_x, arr0_y : np.ndarray
        Target (truth) arrays for variables x and y (same shape).
    arr1_x, arr1_y : np.ndarray
        Prediction arrays for variables x and y (same shape as target).
    axis : int or None, default 0
        None : compute over all axes.
        0 : compute over 0th axis so output has N-1 dimensions.
    bins_x, bins_y : np.ndarray or None, optional
        Explicit bin edges for x and y (else use nbins).
    nbins : int or (int, int), default 50
        Number of bins per variable when bins_x/bins_y not given. A tuple
        gives (nbins_x, nbins_y). Note the joint histogram has nbins_x*nbins_y
        bins, so fewer bins per axis are needed than in the univariate case.
    bin_target_only : bool, default True
        True: for nbins option, base on target truth range only.
        False: for nbins option, base on truth and prediction range.
    typedistance : str, default 'pss'
        Type of distance or score to compute ('pss', 'jsd', 'lhd', 'alhd').
    printBins : bool, default False
        True: print info regarding number of bins and edge values.
    min_freq : int, default 10
        Option for LHD/ALHD: filter out 2D bins with counts <= min_freq.
    max_chunk_bins : int, default 2e7
        Upper limit on (npoints * nbins_x * nbins_y) processed at once, to
        bound memory use for large grids.
    max_chunk_values : int, default 2e7
        Upper limit on (nsamples * npoints) processed at once, bounding the
        int64 bin-index arrays built for each histogram.

    Returns
    -------
    np.ndarray or float
        Array of distribution comparison metrics or a single float.
    """
    if typedistance not in _BIVARIATE_DISTANCE_LIST:
        raise ValueError(
            f"Error: typedistance not recognised for bivariate metric: "
            f"{typedistance}. Options: {_BIVARIATE_DISTANCE_LIST}"
        )

    if axis not in [None, 0]:
        raise ValueError(f"Error: axis not recognised as None or 0: {axis}")

    shapes = {a.shape for a in (arr0_x, arr0_y, arr1_x, arr1_y)}
    if len(shapes) != 1:
        raise ValueError(
            f"Error: Shape mismatch: arr0_x {arr0_x.shape}, arr0_y {arr0_y.shape}, "
            f"arr1_x {arr1_x.shape}, arr1_y {arr1_y.shape}"
        )

    if isinstance(nbins, int):
        nbins_x = nbins_y = nbins
    else:
        nbins_x, nbins_y = nbins
    edges_x = _bivariate_bin_edges(arr0_x, arr1_x, bins_x, nbins_x, bin_target_only)
    edges_y = _bivariate_bin_edges(arr0_y, arr1_y, bins_y, nbins_y, bin_target_only)

    if printBins:
        print(f"x edges: {edges_x[0]}, {edges_x[1]},... {edges_x[-1]}")
        print(f"y edges: {edges_y[0]}, {edges_y[1]},... {edges_y[-1]}")
        print(f"nbins: {len(edges_x)-1} x {len(edges_y)-1}")

    if axis == 0 and arr0_x.ndim < 2:
        axis = None

    # Reshape everything to (nsamples, npoints)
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
    """Season-filter or apply index_fn to ds and return the DataArray for var."""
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
    bins_x: np.ndarray | None = None,
    bins_y: np.ndarray | None = None,
    nbins: int | tuple[int, int] = 50,
    bin_target_only: bool = True,
    printBins: bool = False,
    typedistance: str = "pss",
    min_freq: int = 10,
    **index_kwargs: Any,
) -> xr.Dataset:
    """
    Compute bivariate (joint) distribution comparison metrics between two
    xarray Datasets for a pair of variables.

    Bivariate analogue of calc_pdf_metric_xr: filters by season, handles
    ensemble member dimensions, and flattens along the specified dimensions
    before comparing the joint (var_x, var_y) distributions of target and
    prediction.

    Warnings:
    - The same bins are used over all grid points. When compute scores per
    grid point this may be unfair if locations within the domain have very
    different distributions.
    - Has option to apply index function to var_x and var_y but there
    is currently not an option to use different functions for x and for y,
    e.g. can compare var_x annual max to var_y annual max but not annual min.

    Parameters
    ----------
    x0 : xr.Dataset
        Ground truth dataset.
    x1 : xr.Dataset
        Predicted dataset.
    var_x, var_y : str
        Names of the two variables whose joint distribution is analysed.
    dim : str or tuple of str or None, optional
        Dimensions to compute distance over (e.g. ('time',)).
        None: compute distance over all data flattened.
    index_fn : Callable[..., xr.Dataset | xr.DataArray] or None, optional
        Optional function computing a desired index before metric calculations.
        Called once per variable with ``var=var_x`` / ``var=var_y``.
    season : str | None, optional
        Optional season or month standard name filter.
    member_name : str | None, optional
        Name of member dimension (ensemble prediction).
    emean : bool, default False
        Option to compute ensemble mean of prediction over member_name dimension.
    bins_x, bins_y : np.ndarray or None, optional
        Explicitly defined bin edges for var_x and var_y.
    nbins : int or (int, int), default 50
        Number of bins per variable (or (nbins_x, nbins_y)) when bins not given.
    bin_target_only : bool, default True
        True: base nbins range on target truth range only.
        False: base range on truth and prediction range combined.
    printBins : bool, default False
        Option to print details regarding bins and edges.
    typedistance : str, default 'pss'
        Type of distance or score to compute ('pss', 'jsd', 'lhd', 'alhd').
    min_freq : int, default 10
        Minimum count threshold to filter out sparse 2D bins in LHD/ALHD.
    **index_kwargs : Any
        Additional keyword arguments passed to the index function.

    Returns
    -------
    xr.Dataset
        Dataset of distribution comparison metrics, stored under the variable
        name ``f"{var_x}_{var_y}"``.
    """
    if typedistance not in _BIVARIATE_DISTANCE_LIST:
        raise ValueError(
            f"Error: typedistance not recognised for bivariate metric: "
            f"{typedistance}. Options: {_BIVARIATE_DISTANCE_LIST}"
        )

    out_name = f"{var_x}_{var_y}"

    # Extract just the single variables required
    tx = _get_pdf_input_da(x0, var_x, index_fn, season, index_kwargs)
    ty = _get_pdf_input_da(x0, var_y, index_fn, season, index_kwargs)
    px = _get_pdf_input_da(x1, var_x, index_fn, season, index_kwargs)
    py = _get_pdf_input_da(x1, var_y, index_fn, season, index_kwargs)

    # var_x and var_y must share dimensions within each dataset
    for name, da_x, da_y in (("target", tx, ty), ("prediction", px, py)):
        if set(da_x.dims) != set(da_y.dims):
            raise ValueError(
                f"Error: {name} dims differ between {var_x} {da_x.dims} "
                f"and {var_y} {da_y.dims}."
            )
    ty = ty.transpose(*tx.dims)
    py = py.transpose(*px.dims)

    dim_tuple: tuple[str, ...]
    if dim is None:
        dim_tuple = tuple(str(d) for d in px.dims)
    elif isinstance(dim, str):
        dim_tuple = (dim,)
    else:
        dim_tuple = dim

    # Detect if dim dimensions present in prediction
    pred_dims = list(px.dims)
    for dname in dim_tuple:
        if dname not in pred_dims:
            raise ValueError(
                f"Error; dim dimension '{dname}' not found in dims {pred_dims}. "
                f"Expected something like 'time', 'member', etc."
            )

    # Detect if ensemble dim present in prediction but not target, and expand
    # target to match using expand_dims + broadcast
    extra_member_dim: str | None = None
    if (
        member_name is not None
        and member_name in px.dims
        and member_name not in tx.dims
    ):
        extra_member_dim = member_name
        if emean:
            px = px.mean(dim=member_name)
            py = py.mean(dim=member_name)
            extra_member_dim = None
            pred_dims = list(px.dims)

    if extra_member_dim is not None:
        tx = tx.expand_dims({extra_member_dim: px[extra_member_dim]}).broadcast_like(px)
        ty = ty.expand_dims({extra_member_dim: py[extra_member_dim]}).broadcast_like(py)

    if tx.shape != px.shape or ty.shape != py.shape:
        raise ValueError(
            f"Error: Shape mismatch: Target ({tx.shape}, {ty.shape}), "
            f"Prediction ({px.shape}, {py.shape}). "
            f"Specify member_name if ensemble prediction."
        )

    metric_kwargs: dict[str, Any] = dict(
        bins_x=bins_x,
        bins_y=bins_y,
        nbins=nbins,
        bin_target_only=bin_target_only,
        typedistance=typedistance,
        printBins=printBins,
        min_freq=min_freq,
    )

    # Identify output dimensions i.e. those not in dim dimensions
    output_dims = [d for d in pred_dims if d not in dim_tuple]

    # --- Dask-backed inputs: compute chunk-wise, never gather whole arrays ---
    if any(da.chunks is not None for da in (tx, ty, px, py)):
        return _calc_bivariate_pdf_metric_xr_dask(
            tx,
            ty,
            px,
            py,
            out_name=out_name,
            dim_tuple=dim_tuple,
            output_dims=output_dims,
            **metric_kwargs,
        )

    # --- Special case: output_dims empty => compute metric over all data ---
    if not output_dims:
        dist_out = calc_bivariate_pdf_metric_nparray(
            tx.values, ty.values, px.values, py.values, axis=None, **metric_kwargs
        )
        return xr.Dataset({out_name: dist_out})

    # Transpose to ensure dim dims come first, output_dims last
    ordered_dims = list(dim_tuple) + output_dims
    arrs = [da.transpose(*ordered_dims) for da in (tx, ty, px, py)]
    pred_ref = arrs[2]

    # Flatten all dim dims into a single axis so can compute over 0th dim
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


def _calc_bivariate_pdf_metric_xr_dask(
    tx: xr.DataArray,
    ty: xr.DataArray,
    px: xr.DataArray,
    py: xr.DataArray,
    out_name: str,
    dim_tuple: tuple[str, ...],
    output_dims: list[Any],
    bins_x: np.ndarray | None,
    bins_y: np.ndarray | None,
    nbins: int | tuple[int, int],
    bin_target_only: bool,
    typedistance: str,
    printBins: bool,
    min_freq: int,
    chunk_size: str = "32MiB",
) -> xr.Dataset:
    """
    Dask-aware path of calc_bivariate_pdf_metric_xr: never gathers the full arrays.

    - Bin edges (if not given) are computed once from the global nan-min/max,
      exactly as calc_bivariate_pdf_metric_nparray would, so results match
      the in-memory path.
    - output_dims non-empty: metric computed block-wise over output_dims chunks
      with the dim_tuple dims held in a single chunk (lazy result). Blocks are
      kept to ``chunk_size`` as the 2D histogram needs several int64 arrays
      the size of each block.
    - output_dims empty: 2D histogram counts accumulated chunk-wise and the
      metric computed from the summed counts.
    """
    import dask
    import dask.array as dsa

    nbins_x, nbins_y = (nbins, nbins) if isinstance(nbins, int) else nbins

    # Global bin edges: same rule as _bivariate_bin_edges, computed in one pass
    edges: dict[str, np.ndarray] = {}
    pending: dict[str, tuple[int, list[Any]]] = {}
    for key, bins, nb, a0, a1 in (
        ("x", bins_x, nbins_x, tx, px),
        ("y", bins_y, nbins_y, ty, py),
    ):
        if isinstance(bins, np.ndarray):
            edges[key] = bins
            continue
        if nb < 1:
            raise ValueError(f"Error: nbins not a positive integer: {nb}")
        srcs = [a0] if bin_target_only else [a0, a1]
        reds = []
        for a in srcs:
            d = dsa.asarray(a.data)
            reds += [dsa.nanmin(d), dsa.nanmax(d)]
        pending[key] = (int(nb), reds)
    if pending:
        computed = dask.compute(*[r for _, reds in pending.values() for r in reds])
        i = 0
        for key, (nb, reds) in pending.items():
            vals = computed[i : i + len(reds)]
            i += len(reds)
            lo, hi = min(vals[0::2]), max(vals[1::2])
            edges[key] = np.linspace(lo, hi, nb + 1)
    edges_x, edges_y = edges["x"], edges["y"]

    if printBins:
        print(f"x edges: {edges_x[0]}, {edges_x[1]},... {edges_x[-1]}")
        print(f"y edges: {edges_y[0]}, {edges_y[1]},... {edges_y[-1]}")
        print(f"nbins: {len(edges_x)-1} x {len(edges_y)-1}")

    # --- Metric over all data flattened: accumulate 2D counts chunk-wise ---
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
                pcount[None], qcount[None], bin_area, typedistance, min_freq
            )[0]
        )
        return xr.Dataset({out_name: dist_out})

    # --- Metric per point of output_dims, block-wise ---
    # dim_tuple dims in one chunk; output dims re-chunked to small blocks,
    # identical for all four arrays
    chunk_spec: dict[str, Any] = {d: -1 for d in dim_tuple}
    chunk_spec.update({d: "auto" for d in output_dims})
    # Chunks taken from the data only: "auto" would chunk e.g. float64 2D
    # lat/lon coordinates differently from float32 data. Applying explicit
    # chunks to all four arrays keeps data and coordinates consistent.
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
        # apply_ufunc puts core dims last: move them first and flatten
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
            typedistance=typedistance,
            printBins=False,
            min_freq=min_freq,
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
