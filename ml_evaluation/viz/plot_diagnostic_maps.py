# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

"""
Code to plot a matrices of lat/lon gridded fields from the validation package.

There are two different methods for obtaining data:

1. Pre-validation package NetCDF files -- single-date "event" figures

  ml-eval only stores time-reduced diagnostics, so a single day is never in a
  zarr store: these read the prediction and target NetCDFs directly. This is the
  eyeball check for wrong units, spatial artefacts or over-smoothing, done
  before any metric is trusted.

  `paths` is the same {label: path} mapping as below, except `path` is that
  source's NetCDF file.

  plot_multivar_event_maps()
  - Multiple variables (columns) x multiple models (rows), one figure, one date
  - Same layout and `kind` / `show_truth` behaviour as plot_multivar_skill_maps()

  plot_var_event_maps()
  - A single variable, one model per row; one figure per variable, one date
  - Same layout and `kind` / `show_truth` behaviour as plot_var_skill_maps()

  - Colorbar ranges come from EVENT_VMINMAX (per variable, standard units)

2. Post-validation package Zarr files

  Sources are an ordered ``{label: path}`` mapping, exactly as in the rest of
  ml_evaluation.viz (plot_hexagon, plot_var_skill_scorecard, plot_var_series): the
  label is what appears in the figure, ``path`` is that run's base directory,
  and one variable's stores are read from ``<path>/<var>/``. Nothing is searched
  and no directory layout is assumed.

  There are 2 main types of figures included:

  Both plot ONE index (e.g. "mean") at a time; `kind` says what the model
  panels show -- "raw" (the index itself), "bias", or "relbias" (the bias as a
  percentage of the truth).

  plot_multivar_skill_maps()
  - Multiple variables (columns) x multiple models (rows), one figure
  - Grid is (1 + N models) x len(variables); the truth takes the top row
    (show_truth=False drops it)
  - kind="bias"/"relbias" REPLACES the field in the model rows
  - The map counterpart of plot_multivar_skill_scorecard()
  - Colorbar range and colormap defined by get_example_color_scales()

  plot_var_skill_maps()
  - A single variable, one model per row; one figure per variable listed
  - Truth at position (1,1) with column 1 blank below it (show_truth=False
    drops the column), the model field in column 2
  - kind="bias"/"relbias" ADDS that error as column 3
  - The map counterpart of plot_var_skill_scorecard()
  - Colorbar range and colormap defined by get_example_color_scales()

  Loading is split from drawing -- read_skill_map_metrics() reads one directory's
  fields, render_multivar_maps() / render_var_maps() draw pre-read fields, and the
  plot_* functions are the convenience wrappers over both. Every entry point
  returns the path(s) of the PNG(s) written.

  The name of the zarr file is inferred from the choice of diagnostics.
  Available diagnostics are listed in METRIC_INFO; skill_map_indices() returns the
  ones valid for a given variable.

------------------------------------------------------------------------------
Further details of code

The main plotting function is plot_map_matrix_pcolormesh() from
https://github.com/RosieEade/plotting_code

There are also a selection of functions related:

- Data loading
  get_variable_info()
  - This uses a dictionary to provide data information for specific metrics
    including the name of the required Zarr file and related text needed for
    plots.
  - There is a flag <variable_specific> that will raise an error if a metric
    is demanded in relation to a predicted variable that is unconnected.

  reduce_mem_dim()
  - If the prediction contains more than 1 ensemble member, the plotting
    functions have the option to plot a single member or the ensemble mean
    using the arguments
        member_dim="member",
        member_num=0,
    which are passed to reduce_mem_dim() to filter the data correctly.
  - This is necessary for the target and single members too as they are given
    a member dimension of length 1 to maintain consistency across all ML model
    submissions.

- Data alignment and color scales:

  get_units_scale()
  - if the metrics are in the same units as the original prediction data
    (e.g. for mean bias etc), this makes sure the units are standardised
    to a preference for mm/day for pr and hPa for psl as this makes the
    color bar look nicer.
  - it also decides the format of the units e.g. mm/day not mm day-1

  get_example_color_scales()
  - This has some pre-populated choices for colorscale ranges and for colormaps.
  - It is not exhaustive; add your own (metric, variable) entries as needed.

  resolve_styles()
  - Decides the range and colormap of every panel, in this order:
      1. the caller's vminmax / vminmax_bias / cmap / cmap_bias (one value, or
         a {var: value} mapping for a figure spanning several variables),
      2. get_example_color_scales(),
      3. a range derived from the data and SHARED by every panel of that
         variable in the figure (symmetric about zero for the error panels).
  - Rule 3 means an unlisted (metric, variable) still gives comparable panels,
    instead of matplotlib stretching each map to its own min/max.


------------------------------------------------------------------------------
Example calls

import plot_diagnostic_maps as pf

# --------------------
# plot_multivar_event_maps() / plot_var_event_maps()   (paths point at NetCDF files)

event_paths = {
    "RCM":    "/home/target.nc",       # the truth, named by reference= below
    "MODEL1": "/home/prediction1.nc",
    "MODEL2": "/home/prediction2.nc",
}
out_dir = "/home/PLOTS/"
variable_list = ["tas", "hurs", "tasmax", "psl", "tasmin", "uas", "pr", "vas"]

pf.plot_multivar_event_maps(event_paths, out_dir, variable_list, "1983-08-15",
                       reference="RCM", experiment_info="perfect predictors")

pf.plot_var_event_maps(event_paths, out_dir, ["pr"], "1983-08-15",
                  kind="bias", reference="RCM")

# --------------------
# plot_multivar_skill_maps() / plot_var_skill_maps()
#   One variable's stores are read from <path>/<var>, e.g.
#   "/home/historical_perfect/MODEL1/ANN/pr/metrics_fast_field.zarr"

paths = {
    "MODEL1": "/home/historical_perfect/MODEL1/ANN",
    "MODEL2": "/home/historical_perfect/MODEL2/ANN",
}
out_dir = "/home/historical_perfect/PLOTS/"
variable_list = ["tas", "hurs", "tasmax", "psl", "tasmin", "uas", "pr", "vas"]

# one figure: variables across, models down, truth on top
pf.plot_multivar_skill_maps(paths, out_dir, variable_list, metric="mean", season="annual",
                      experiment_info="perfect predictors")

# the same grid, but the model rows showing the bias instead of the field
pf.plot_multivar_skill_maps(paths, out_dir, variable_list, metric="mean", kind="bias")

# one figure per variable: truth at (1,1), models down column 2
pf.plot_var_skill_maps(paths, out_dir, ["pr"], metric="mean", reference="MODEL1")

# ... plus a relative-bias column 3
pf.plot_var_skill_maps(paths, out_dir, ["pr"], metric="mean", kind="relbias")

"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import os
from typing import Any

import numpy as np
import xarray as xr

import matplotlib

matplotlib.use(
    "Agg"
)  # Improves plotting efficiency. Remove if you want to pause code and view plots within a run.
import matplotlib.pyplot as plt

import cartopy.crs as ccrs
import cartopy.feature

from ml_evaluation.transformations import (
    canonical_units_read_values,
    canonicalize_units,
    precip_kind_from_label,
    units_label_recognised,
)
from ml_evaluation.viz.plot_hexagon import (
    metrics_dir,
    normalize_paths,
    select_member,
)

_FAST_FIELD_STORE = "metrics_fast_field.zarr"
_FAST_PR_FIELD_STORE = "metrics_fast_pr_field.zarr"
_SLOW_FIELD_STORE = "metrics_slow_field.zarr"
_SLOW_PR_FIELD_STORE = "metrics_slow_pr_field.zarr"
_SLOW_TASMAX_FIELD_STORE = "metrics_slow_tasmax_field.zarr"
_SLOW_TASMIN_FIELD_STORE = "metrics_slow_tasmin_field.zarr"
_MV_FIELD_STORE = "metrics_mv_field.zarr"
_UNIT_NO_DAYS = "no. days"
_UNIT_CORRELATION = "correlation"

_EXAMPLE_MEAN_VMINMAX: dict[str, list[float]] = {
    "pr": [0, 40],
    "tas": [290, 305],
    "tasmax": [290, 305],
    "tasmin": [290, 305],
    "uas": [-2, 2],
    "vas": [-2, 2],
    "psl": [1008, 1012],
    "hurs": [70, 90],
}


def _is_panel_skipped(
    index: int,
    lon_list: Sequence[Any],
    lat_list: Sequence[Any],
    data_list: Sequence[Any],
) -> bool:
    """
    Return True when panel ``index`` has no data or coordinates to plot.

    Parameters
    ----------
    index : int
        Flat panel index.
    lon_list : Sequence[Any]
        Per-panel longitude arrays (or ``None``).
    lat_list : Sequence[Any]
        Per-panel latitude arrays (or ``None``).
    data_list : Sequence[Any]
        Per-panel 2D data arrays (or ``None``).

    Returns
    -------
    bool
        True if the panel should be skipped.
    """
    if index >= len(data_list):
        return True
    return (
        data_list[index] is None or lon_list[index] is None or lat_list[index] is None
    )


def _compute_matrix_figsize(
    lon_list: Sequence[Any],
    lat_list: Sequence[Any],
    data_list: Sequence[Any],
    ncols: int,
    nrows: int,
    figwidth: float | None,
    figheight: float | None,
    panel_size: float,
) -> tuple[float, float]:
    """
    Resolve ``(width, height)`` in inches for a pcolormesh map matrix.

    Parameters
    ----------
    lon_list : Sequence[Any]
        Per-panel longitude arrays.
    lat_list : Sequence[Any]
        Per-panel latitude arrays.
    data_list : Sequence[Any]
        Per-panel 2D data arrays.
    ncols : int
        Number of columns in the subplot grid.
    nrows : int
        Number of rows in the subplot grid.
    figwidth : float | None
        Explicit figure width override in inches, or ``None``.
    figheight : float | None
        Explicit figure height override in inches, or ``None``.
    panel_size : float
        Baseline size in inches per panel when auto-computing dimensions.

    Returns
    -------
    tuple[float, float]
        Resolved ``(width, height)`` in inches.
    """
    if figwidth is not None and figheight is not None:
        return figwidth, figheight
    aspect_ratios: list[float] = []
    for i in range(len(data_list)):
        if _is_panel_skipped(i, lon_list, lat_list, data_list):
            continue
        lon_span = float(np.nanmax(lon_list[i]) - np.nanmin(lon_list[i]))
        lat_span = float(np.nanmax(lat_list[i]) - np.nanmin(lat_list[i]))
        if lat_span > 0:
            aspect_ratios.append(lon_span / lat_span)
    mean_aspect = float(
        np.clip(np.mean(aspect_ratios) if aspect_ratios else 1.0, 0.3, 3.0)
    )
    resolved_width = ncols * panel_size * mean_aspect if figwidth is None else figwidth
    resolved_height = nrows * panel_size * 1.15 if figheight is None else figheight
    return resolved_width, resolved_height


def _valid_panel_seq(seq: Sequence[Any] | None, required: int) -> Sequence[Any] | None:
    """
    Return ``seq`` when it covers at least ``required`` panels, else ``None``.

    Parameters
    ----------
    seq : Sequence[Any] | None
        Optional per-panel metadata sequence.
    required : int
        Minimum number of entries needed.

    Returns
    -------
    Sequence[Any] | None
        ``seq`` if long enough, otherwise ``None``.
    """
    if seq is not None and len(seq) >= required:
        return seq
    return None


def _draw_matrix_panel(
    ax: Any,
    lon: Any,
    lat: Any,
    data: Any,
    vminmax_entry: Any,
    color_map: Any,
    title: str | None,
    cbartitle: str | None,
    title_fs: float | None,
    incl_corner_mean: bool,
) -> None:
    """
    Render a single PlateCarree pcolormesh panel with coastlines and colorbar.

    Parameters
    ----------
    ax : Any
        Cartopy GeoAxes for the panel.
    lon : Any
        Longitude coordinates for the panel.
    lat : Any
        Latitude coordinates for the panel.
    data : Any
        2D gridded field to render.
    vminmax_entry : Any
        Optional 2-element ``(vmin, vmax)`` sequence.
    color_map : Any
        Matplotlib colormap for ``pcolormesh``.
    title : str | None
        Optional panel title.
    cbartitle : str | None
        Optional horizontal colorbar label.
    title_fs : float | None
        Optional title font size.
    incl_corner_mean : bool
        If True, annotate the top-right corner with the spatial ``nanmean``.

    Returns
    -------
    None
    """
    ivmin, ivmax = (
        (vminmax_entry[0], vminmax_entry[1])
        if vminmax_entry is not None and len(vminmax_entry) == 2
        else (None, None)
    )
    im_ax = ax.pcolormesh(
        lon,
        lat,
        data,
        vmin=ivmin,
        vmax=ivmax,
        cmap=color_map,
        transform=ccrs.PlateCarree(),
        shading="auto",
    )
    if title is not None:
        ax.set_title(title, fontsize=title_fs)
    if incl_corner_mean:
        mean_val = np.nanmean(data)
        ax.text(
            0.98,
            0.98,
            f"{mean_val:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )
    ax.coastlines(resolution="50m")
    ax.add_feature(cartopy.feature.BORDERS, linewidth=0.5)
    cbar = plt.colorbar(im_ax, ax=ax, orientation="horizontal", pad=0.01)
    if cbartitle is not None:
        cbar.set_label(cbartitle)


# ----------------------------------------------------------------------------
def plot_map_matrix_pcolormesh(
    lon_list: Sequence[Any],
    lat_list: Sequence[Any],
    data_list: Sequence[Any],
    ncols: int = 1,
    nrows: int = 1,
    vminmax: Sequence[Any] | None = None,
    filepath: str = "filepath.png",
    title_list: Sequence[str | None] | None = None,
    cbartitle_list: Sequence[str | None] | None = None,
    color_map_list: Sequence[Any] | None = None,
    panel_size: float = 4.0,
    **kwargs: Any,
) -> str:
    """
    Plot a matrix of lat/lon gridded fields using pcolormesh on PlateCarree.

    Each element of the input lists corresponds to one panel in row-major order.
    Setting an entry to ``None`` skips that cell and turns its axis off.

    Parameters
    ----------
    lon_list : Sequence[Any]
        Longitude arrays, one per panel (or ``None`` to skip).
    lat_list : Sequence[Any]
        Latitude arrays, one per panel (or ``None`` to skip).
    data_list : Sequence[Any]
        2D data arrays, one per panel (or ``None`` to skip).
    ncols : int, default 1
        Number of columns in the subplot grid.
    nrows : int, default 1
        Number of rows in the subplot grid.
    vminmax : Sequence[Any] | None, optional
        Per-panel ``(vmin, vmax)`` colour scale limits.
    filepath : str, default "filepath.png"
        Output PNG file path.
    title_list : Sequence[str | None] | None, optional
        Per-panel axis titles.
    cbartitle_list : Sequence[str | None] | None, optional
        Per-panel colourbar labels.
    color_map_list : Sequence[Any] | None, optional
        Per-panel matplotlib colormaps.
    panel_size : float, default 4.0
        Baseline size in inches used when figure dimensions are auto-computed.
    **kwargs : Any
        Optional display keywords: ``figwidth`` (or legacy ``FIGWIDTH``),
        ``figheight`` (or legacy ``FIGHEIGHT``), ``title_fs``, ``figtitle``,
        and ``incl_corner_mean`` (default True).

    Returns
    -------
    str
        Path to the saved PNG file.
    """
    figwidth: float | None = kwargs.pop("figwidth", kwargs.pop("FIGWIDTH", None))
    figheight: float | None = kwargs.pop("figheight", kwargs.pop("FIGHEIGHT", None))
    title_fs: float | None = kwargs.pop("title_fs", None)
    figtitle: str | None = kwargs.pop("figtitle", None)
    incl_corner_mean: bool = bool(kwargs.pop("incl_corner_mean", True))
    if kwargs:
        raise TypeError(
            f"plot_map_matrix_pcolormesh() got unexpected keyword arguments: {sorted(kwargs)}"
        )

    len_data_list = len(data_list)
    if len(lon_list) != len_data_list or len(lat_list) != len_data_list:
        raise ValueError("Input lists must have the same length.")
    if len_data_list > ncols * nrows:
        raise ValueError("Input lists must have length <= ncols*nrows.")

    resolved_w, resolved_h = _compute_matrix_figsize(
        lon_list, lat_list, data_list, ncols, nrows, figwidth, figheight, panel_size
    )
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(resolved_w, resolved_h),
        subplot_kw={"projection": ccrs.PlateCarree()},
        constrained_layout=True,
        squeeze=False,
    )

    valid_vminmax = _valid_panel_seq(vminmax, len_data_list)
    valid_titles = _valid_panel_seq(title_list, len_data_list)
    valid_cbars = _valid_panel_seq(cbartitle_list, len_data_list)
    resolved_cmaps: Sequence[Any] = (
        _valid_panel_seq(color_map_list, len_data_list)
        or [plt.get_cmap("hot_r")] * len_data_list
    )

    for panel_idx, ax in enumerate(axes.flat):
        if _is_panel_skipped(panel_idx, lon_list, lat_list, data_list):
            ax.axis("off")
            continue
        _draw_matrix_panel(
            ax,
            lon_list[panel_idx],
            lat_list[panel_idx],
            data_list[panel_idx],
            valid_vminmax[panel_idx] if valid_vminmax is not None else None,
            resolved_cmaps[panel_idx],
            valid_titles[panel_idx] if valid_titles is not None else None,
            valid_cbars[panel_idx] if valid_cbars is not None else None,
            title_fs,
            incl_corner_mean,
        )

    if figtitle is not None:
        fig.suptitle(figtitle)
    print(filepath)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return filepath


# ----------------------------------------------------------------------------
def check_latlon_field(ds, latlon_dims):
    """
    Check that a DataArray/Dataset has exactly the expected lat/lon
    dimensions and nothing else (e.g. no leftover member or time
    dimension), raising an informative error if not.

    Parameters
    ----------
    ds : xarray.DataArray or xarray.Dataset
        Object whose `.dims` should equal `latlon_dims` exactly.
    latlon_dims : list of str
        The two expected dimension names, e.g. ["lat", "lon"]
        (adjust if your coordinates are named e.g. "latitude"/
        "longitude").

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If `ds.dims` is not exactly equal to `set(latlon_dims)`.
        The message lists any unexpected extra dimensions (with a
        hint to check `member_dim`/`member_num`) and/or any missing
        expected dimensions.
    """
    expected_dims = set(latlon_dims)
    actual_dims_ds = set(ds.dims)
    if actual_dims_ds != expected_dims:
        extra = actual_dims_ds - expected_dims
        missing = expected_dims - actual_dims_ds
        msg = f"Expected only {expected_dims} dims, got {actual_dims_ds}."
        if extra:
            sizes = {d: ds.sizes[d] for d in extra}
            msg += f" Unexpected extra dims: {extra} (sizes: {sizes})."
            msg += " Check if need to specify a single member with member_dim and member_num)."
        if missing:
            msg += f" Missing expected dims: {missing}."
        raise ValueError(msg)


def _resolve_pr_scale(data: xr.DataArray, units: str | None) -> float:
    """
    Determine the multiplicative factor to convert precipitation to ``mm/day``.

    Parameters
    ----------
    data : xr.DataArray
        Precipitation data array used for heuristic fallback when units are missing.
    units : str | None
        Declared units attribute string, if any.

    Returns
    -------
    float
        Scale factor (``86400.0`` or ``1.0``).
    """
    kind = precip_kind_from_label(units)
    if kind == "flux":
        return 86400.0
    if kind == "daily":
        return 1.0
    if data.max() > 1:
        print(
            f"WARNING: pr has units = {units}, i.e. unknown or missing: assume mm/day"
        )
        return 1.0
    print(
        f"WARNING: pr has units = {units}, i.e. unknown or missing: "
        "assume kg/m2/s so convert to mm/day"
    )
    return 86400.0


def _resolve_psl_scale(data: xr.DataArray, units: str | None) -> float:
    """
    Determine the multiplicative factor to convert sea-level pressure to ``hPa``.

    Parameters
    ----------
    data : xr.DataArray
        Pressure data array used for heuristic fallback when units are missing.
    units : str | None
        Declared units attribute string, if any.

    Returns
    -------
    float
        Scale factor (``0.01`` or ``1.0``).
    """
    if units == "Pa":
        return 1.0 / 100.0
    if units == "hPa":
        return 1.0
    if data.max() < 5000:
        print(f"WARNING: psl has units = {units}, i.e. unknown or missing: assume hPa")
        return 1.0
    print(
        f"WARNING: psl has units = {units}, i.e. unknown or missing: "
        "assume Pa so convert to hPa"
    )
    return 1.0 / 100.0


# ----------------------------------------------------------------------------
def get_units_scale(
    ds: xr.Dataset,
    var: str,
    is_zarr: bool = False,
) -> tuple[float, str | None]:
    """
    Work out a multiplicative scale factor to convert a variable to display units.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing the field under ``var`` (NetCDF) or ``"value"`` (Zarr).
    var : str
        Variable name (``"pr"``, ``"uas"``, ``"vas"``, ``"sfcWind"``, ``"psl"``,
        or others).
    is_zarr : bool, default False
        Set True when reading a Zarr diagnostics store whose array is ``ds["value"]``.

    Returns
    -------
    tuple[float, str | None]
        Multiplicative scale factor and normalised display units string.
    """
    data = ds["value"] if is_zarr else ds[var]
    units: str | None = data.attrs.get("units")
    if var == "pr":
        return _resolve_pr_scale(data, units), "mm/day"
    if var in {"uas", "vas", "sfcWind"}:
        if units not in {"m/s", "m s-1", "m.s-1"}:
            print(
                f"WARNING: {var} has units = {units}, i.e. unknown or missing: assume m/s"
            )
        return 1.0, "m/s"
    if var == "psl":
        return _resolve_psl_scale(data, units), "hPa"
    return 1.0, units


# ----------------------------------------------------------------------------
def get_example_color_scales(
    variable_name: str,
    metric_name: str,
) -> tuple[list[float | None], str, list[float | None], str]:
    """
    Look up example colour bar scales and colormaps for a variable/metric pair.

    Assumes standard display units (precipitation in mm/day, temperature in K,
    winds in m/s, pressure in hPa, relative humidity in %).

    Parameters
    ----------
    variable_name : str
        Name of the variable being plotted, e.g. ``"pr"``, ``"tas"``, ``"psl"``.
    metric_name : str
        Diagnostic key, e.g. ``"mean"``, ``"acorr"``, ``"mv_pcorr"``, ``"mv_scorr"``.

    Returns
    -------
    tuple[list[float | None], str, list[float | None], str]
        ``(vminmax, cmap_name, vminmax_bias, cmap_name_bias)``.
    """
    cmap_name_bias = "BrBG" if variable_name == "pr" else "RdBu_r"
    if metric_name == "mean" and variable_name in _EXAMPLE_MEAN_VMINMAX:
        return (
            list(_EXAMPLE_MEAN_VMINMAX[variable_name]),
            "hot_r",
            [None, None],
            cmap_name_bias,
        )
    if metric_name == "acorr" and variable_name == "pr":
        return [0, 0.6], "hot_r", [-0.3, 0.3], "PiYG_r"
    if metric_name in {"mv_pcorr", "mv_scorr"} and variable_name == "pr":
        return [-0.9, 0.9], "PiYG_r", [-0.06, 0.06], "PiYG_r"

    print(
        "WARNING: color scales not set by get_example_color_scales() so may not match."
    )
    return [None, None], "hot_r", [None, None], cmap_name_bias


# ----------------------------------------------------------------------------
# Plotting metadata per diagnostic metric, keyed by metric name:
#   (title_name, units, variable_units, zarr_name, var_specific)
# Module level so the catalogue can be introspected -- see `skill_map_indices`.
METRIC_INFO = {
    # fast (basic) track metrics
    "mean": ("Climatology mean", "", True, _FAST_FIELD_STORE, None),
    "p99": ("99% Quantile", "", True, _FAST_FIELD_STORE, None),
    "p1": ("1% Quantile", "", True, _FAST_FIELD_STORE, None),
    "max1day": ("Mean of max1day", "", True, _FAST_FIELD_STORE, None),
    "min1day": ("Mean of min1day", "", True, _FAST_FIELD_STORE, None),
    "acorr": (
        "Auto-correlation",
        _UNIT_CORRELATION,
        False,
        _FAST_FIELD_STORE,
        None,
    ),
    # pr: fast (basic) track metrics
    "p98wet": (
        "98% Quantile (wet days)",
        "",
        True,
        _FAST_PR_FIELD_STORE,
        "pr",
    ),
    "sdii": (
        "Simple Daily Intensity Index",
        "",
        True,
        _FAST_PR_FIELD_STORE,
        "pr",
    ),
    "r1": ("Mean of r1", _UNIT_NO_DAYS, False, _FAST_PR_FIELD_STORE, "pr"),
    # slow (extended) track metrics
    "annstd": (
        "Annual standard deviation",
        "",
        True,
        _SLOW_FIELD_STORE,
        None,
    ),
    "p90": ("90% Quantile", "", True, _SLOW_FIELD_STORE, None),
    # pr: slow (extended) track metrics
    "p90wet": (
        "90% Quantile (wet days)",
        "",
        True,
        _SLOW_PR_FIELD_STORE,
        "pr",
    ),
    "r10": ("Mean of r10", _UNIT_NO_DAYS, False, _SLOW_PR_FIELD_STORE, "pr"),
    "cdd": ("Mean of cdd", _UNIT_NO_DAYS, False, _SLOW_PR_FIELD_STORE, "pr"),
    "cwd": ("Mean of cwd", _UNIT_NO_DAYS, False, _SLOW_PR_FIELD_STORE, "pr"),
    # tasmax: slow (extended) track metrics
    "su": (
        "Mean no. Summer days",
        _UNIT_NO_DAYS,
        False,
        _SLOW_TASMAX_FIELD_STORE,
        "tasmax",
    ),
    "hot": (
        "Mean no. Hot days",
        _UNIT_NO_DAYS,
        False,
        _SLOW_TASMAX_FIELD_STORE,
        "tasmax",
    ),
    "ice": (
        "Mean no. Ice days",
        _UNIT_NO_DAYS,
        False,
        _SLOW_TASMAX_FIELD_STORE,
        "tasmax",
    ),
    # tasmin: slow (extended) track metrics
    "tropnight": (
        "Mean no. Tropical nights",
        _UNIT_NO_DAYS,
        False,
        _SLOW_TASMIN_FIELD_STORE,
        "tasmin",
    ),
    "frost": (
        "Mean no. Frost days",
        _UNIT_NO_DAYS,
        False,
        _SLOW_TASMIN_FIELD_STORE,
        "tasmin",
    ),
    # multivariate metrics
    "mv_pcorr": (
        "MV Pearson correlation",
        _UNIT_CORRELATION,
        False,
        _MV_FIELD_STORE,
        None,
    ),
    "mv_scorr": (
        "MV Spearman correlation",
        _UNIT_CORRELATION,
        False,
        _MV_FIELD_STORE,
        None,
    ),
}


# ----------------------------------------------------------------------------
def get_variable_info(
    metric_name: str,
) -> tuple[str, str, bool, str, str | None]:
    """
    Look up default plotting metadata for a given diagnostic metric.

    Parameters
    ----------
    metric_name : str
        Name of the diagnostic metric in ``METRIC_INFO``.

    Returns
    -------
    tuple[str, str, bool, str, str | None]
        ``(title_name, units, variable_units, zarr_name, var_specific)``.
    """
    try:
        title_name, units, variable_units, zarr_name, var_specific = METRIC_INFO[
            metric_name
        ]
    except KeyError:
        raise ValueError(f"Unknown metric_name: {metric_name!r}") from None

    return title_name, units, variable_units, zarr_name, var_specific


# ----------------------------------------------------------------------------
def reduce_mem_dim(ds, member_dim, member_num):
    """
    Reduce an ensemble-member dimension down to a single member (or
    the ensemble mean), so the resulting field is ready for 2D
    lat/lon plotting.

    Parameters
    ----------
    ds : xarray.DataArray or xarray.Dataset
        Field that may contain a member dimension named
        `member_dim`.
    member_dim : str or None
        Name of the ensemble-member dimension to look for. If None,
        or if `member_dim` is not present in `ds.dims`, a warning is
        printed and `ds` is returned unchanged (see Returns).
    member_num : int
        Which member to select:
        - If < 0: average over the member dimension (ensemble mean).
        - If it matches a value in `ds[member_dim]`: select that
          member.
        - Otherwise: fall back to the first member (index 0) and
          print a warning.

    Returns
    -------
    ds : xarray.DataArray or xarray.Dataset
        The field with the member dimension removed (via selection
        or averaging), or unchanged if `member_dim` was None or not
        present in `ds.dims`.
    member_num : int
        The member number actually used: unchanged if averaging
        (negative) or if the requested member existed; 0 if it had
        to fall back to the first member of an existing
        `member_dim`; unchanged (echoing back the input) if
        `member_dim` itself was None or absent, since `ds` is left
        untouched in that case.
    """
    reduced = select_member(ds, member_dim, member_num)
    if member_dim is None or member_dim not in ds.dims:
        return ds, member_num
    if member_num >= 0 and member_num not in np.asarray(ds[member_dim].values):
        return reduced, 0
    return reduced, member_num


# ============================================================================
# Aligned API: `{label: path}` locating, read_* / render_* split
# ============================================================================
# The entry points below follow the same conventions as the rest of
# ``ml_evaluation.viz`` (plot_hexagon, plot_var_skill_scorecard, plot_var_series):
#
#   * sources are an explicit ``{label: path}`` mapping -- ``path`` is one run's
#     base directory and one variable's stores live in ``<path>/<var>/``, exactly
#     as ``metrics_dir`` resolves it. Nothing is searched and no directory layout
#     is assumed;
#   * loading is split from drawing: ``read_skill_map_metrics`` depends only on
#     ml-eval's output format, ``render_*`` take pre-read fields, and ``plot_*``
#     are the convenience wrappers over both;
#   * ``season`` is a label for the title and the file name only;
#   * each entry point returns the path(s) of the PNG(s) written.


def skill_map_indices(var=None):
    """Metric keys that can be mapped, optionally filtered by variable.

    Mirrors ``plot_var_series.series_indices`` / ``plot_var_skill_scorecard.
    var_skill_columns``: the catalogue of what this module can plot, so callers
    can discover it instead of guessing.

    Parameters
    ----------
    var : str, optional
        Variable name. When given, variable-specific metrics belonging to other
        variables are dropped (e.g. ``p98wet`` only survives for ``pr``).

    Returns
    -------
    list of str
        Metric keys, in catalogue order.
    """
    keys = []
    for key, (_title, _units, _var_units, _zarr, var_specific) in METRIC_INFO.items():
        if var is None or var_specific is None or var_specific == var:
            keys.append(key)
    return keys


def _member_tag(member_num):
    """Filename suffix identifying the member plotted (empty for member 0)."""
    if member_num is None or member_num == 0:
        return ""
    return "_em" if member_num < 0 else f"_m{int(member_num)}"


def _season_suffix(season):
    """Filename/title fragment for a season label (empty when season is None)."""
    return "" if season is None else f"_{season}"


# Dimensions that are never horizontal: anything left over after selecting a
# diagnostic and a member means the field was not reduced to a map.
NON_SPATIAL_DIMS = frozenset(
    {"time", "member", "diagnostic", "year", "month", "wavenumber", "bins", "quantile"}
)


def horizontal_dims(da, latlon_dims=None):
    """The two horizontal dimension names of a reduced field.

    ``latlon_dims=None`` (the default) reads them off the data, so a regular
    grid (``lat``/``lon``) and a curvilinear one (``y``/``x`` with 2-D lat/lon
    coordinates, as CORDEX rotated/Lambert grids are) both work without the
    caller having to say which. Pass an explicit pair to override.

    Raises
    ------
    ValueError
        If the field does not reduce to exactly two horizontal dimensions.
    """
    if latlon_dims is not None:
        return tuple(latlon_dims)
    dims = tuple(da.dims)
    leftover = [d for d in dims if d in NON_SPATIAL_DIMS]
    if leftover or len(dims) != 2:
        raise ValueError(
            f"expected a 2-D field, got dims {dims}"
            + (f" including {leftover}" if leftover else "")
            + ". Check member_dim / member_num, or name the horizontal dims "
            "explicitly with latlon_dims."
        )
    return dims


def plot_coords(ds, da, dims):
    """The (lat, lon) arrays to draw ``da`` with.

    Prefers the ``lat``/``lon`` coordinates when the file carries them -- on a
    curvilinear grid those are the 2-D fields pcolormesh needs, while the dims
    are ``y``/``x`` -- and falls back to the dimension coordinates otherwise.
    """
    if "lat" in ds.coords and "lon" in ds.coords:
        return ds["lat"].values, ds["lon"].values
    return da[dims[0]].values, da[dims[1]].values


# What a model panel can show: the index itself, its error against the truth, or
# that error as a percentage of the truth.
PANEL_KINDS = ("raw", "bias", "relbias")


def _compute_relbias_field(
    raw: np.ndarray | None,
    targ: np.ndarray | None,
) -> np.ndarray | None:
    """
    Compute percentage relative bias ``100 * (raw - targ) / targ``, masking near-zero truth.

    Parameters
    ----------
    raw : np.ndarray | None
        Model field array.
    targ : np.ndarray | None
        Reference truth field array.

    Returns
    -------
    np.ndarray | None
        Relative bias field in percent, or ``None`` if either input is ``None``.
    """
    if targ is None or raw is None:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = 100.0 * (raw - targ) / targ
    return np.where(np.abs(targ) < 1e-12, np.nan, rel)


def _extract_skill_map_fields(
    ds: xr.Dataset,
    metric: str,
    wanted: set[str],
    member_dim: str | None,
    member_num: int,
    latlon_dims: tuple[str, str] | None,
    scale: float,
) -> tuple[dict[str, np.ndarray | None], tuple[str, str] | None, xr.DataArray | None]:
    """
    Extract and scale requested 2D diagnostic fields from an opened Zarr dataset.

    Parameters
    ----------
    ds : xr.Dataset
        Opened Zarr diagnostics dataset.
    metric : str
        Metric key.
    wanted : set[str]
        Subset of ``{"targ", "raw", "bias"}`` to read.
    member_dim : str | None
        Ensemble dimension name, or ``None``.
    member_num : int
        Member index (``>= 0``) or negative for ensemble mean.
    latlon_dims : tuple[str, str] | None
        Optional explicit horizontal dimension pair.
    scale : float
        Multiplicative unit scale factor.

    Returns
    -------
    tuple[dict[str, np.ndarray | None], tuple[str, str] | None, xr.DataArray | None]
        Extracted fields mapping, resolved horizontal dims, and a reference DataArray.
    """
    diag_of = {"targ": "targ", "raw": "pred", "bias": "bias"}
    fields: dict[str, np.ndarray | None] = {}
    dims: tuple[str, str] | None = None
    ref_da: xr.DataArray | None = None
    for kind in ("targ", "raw", "bias"):
        if kind not in wanted:
            continue
        try:
            da = ds["value"].sel(diagnostic=f"{diag_of[kind]}_{metric}_field").load()
        except KeyError:
            fields[kind] = None
            continue
        da = select_member(da, member_dim, 0 if kind == "targ" else member_num)
        if dims is None:
            dims, ref_da = horizontal_dims(da, latlon_dims), da
        check_latlon_field(da, list(dims))
        fields[kind] = da.values * scale
    return fields, dims, ref_da


def read_skill_map_metrics(
    metrics_dir: str,
    var: str,
    metric: str = "mean",
    *,
    kinds: tuple[str, ...] | list[str] = ("targ", "raw", "bias"),
    member_dim: str | None = "member",
    member_num: int = 0,
    latlon_dims: tuple[str, str] | None = None,
) -> dict[str, Any] | None:
    """
    Read map fields of one diagnostic for one variable from a metrics directory.

    The truth field is always read at member 0; ``member_num`` applies to model
    fields only.

    Parameters
    ----------
    metrics_dir : str
        Directory holding the zarr stores (e.g. ``<path>/<var>``).
    var : str
        Variable the metrics describe.
    metric : str, default "mean"
        Metric key; see :func:`skill_map_indices`.
    kinds : tuple[str, ...] | list[str], default ("targ", "raw", "bias")
        Which fields to read (``"targ"`` and/or entries of ``PANEL_KINDS``).
    member_dim : str | None, default "member"
        Name of the ensemble dimension, or ``None``.
    member_num : int, default 0
        Member index (``>= 0``) or negative for ensemble mean.
    latlon_dims : tuple[str, str] | None, optional
        Optional explicit horizontal dimension pair.

    Returns
    -------
    dict[str, Any] | None
        Bundle dict holding scaled 2D fields, coordinates, and display metadata,
        or ``None`` when the store or fields are missing.
    """
    title_name, units, variable_units, zarr_name, var_specific = get_variable_info(
        metric
    )
    if var_specific is not None and var != var_specific:
        raise ValueError(
            f"Metric {metric} only suitable for variable {var_specific}, "
            f"but variable loaded is {var}"
        )
    unknown = [k for k in kinds if k not in ("targ",) + PANEL_KINDS]
    if unknown:
        raise ValueError(
            f"unknown kinds {unknown}; expected 'targ' or one of {PANEL_KINDS}."
        )

    store = os.path.join(metrics_dir, zarr_name)
    if not os.path.isdir(store):
        return None
    ds = xr.open_zarr(store)

    scale: float = 1.0
    resolved_units: str | None = units
    if variable_units:
        scale, resolved_units = get_units_scale(ds, var, is_zarr=True)

    vminmax, cmap_name, vminmax_bias, cmap_name_bias = get_example_color_scales(
        var, metric
    )

    wanted = set(kinds)
    if "relbias" in wanted:
        wanted |= {"targ", "raw"}

    fields, dims, ref_da = _extract_skill_map_fields(
        ds, metric, wanted, member_dim, member_num, latlon_dims, scale
    )
    if dims is None:
        return None

    if "relbias" in kinds:
        fields["relbias"] = _compute_relbias_field(
            fields.get("raw"), fields.get("targ")
        )

    filtered_fields = {k: v for k, v in fields.items() if k in kinds}
    lat, lon = plot_coords(ds, ref_da, dims)

    return {
        "fields": filtered_fields,
        "lat": lat,
        "lon": lon,
        "units": resolved_units,
        "title": title_name,
        "vminmax": vminmax,
        "cmap": cmap_name,
        "vminmax_bias": vminmax_bias,
        "cmap_bias": cmap_name_bias,
    }


def _is_set(vminmax):
    """True when a catalogue range actually pins both ends."""
    return bool(vminmax) and vminmax[0] is not None and vminmax[1] is not None


def _shared_range(fields, symmetric=False):
    """A single range covering every panel of one variable in the figure.

    Used only when neither the caller nor :func:`get_example_color_scales`
    pinned one, so panels of the same variable stay comparable instead of each
    being stretched to its own min/max. ``symmetric`` centres the range on zero,
    which is what an error field needs.
    """
    vals = [np.asarray(f, dtype=float).ravel() for f in fields if f is not None]
    vals = np.concatenate(vals) if vals else np.array([])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return [None, None]
    if symmetric:
        m = float(np.max(np.abs(vals)))
        return [-m, m] if m > 0 else [None, None]
    return [float(vals.min()), float(vals.max())]


def _pick(override, var):
    """One variable's slice of an override that may be per-variable."""
    if isinstance(override, dict):
        return override.get(var)
    return override


def _resolve_color_range(
    override: Any,
    var: str,
    catalogue_range: Any,
    fields: Sequence[Any],
    symmetric: bool,
) -> Any:
    """
    Resolve ``[vmin, vmax]`` using override > catalogue > shared data range precedence.

    Parameters
    ----------
    override : Any
        Caller override (pair, ``"auto"``, per-variable dict, or ``None``).
    var : str
        Variable name for per-variable overrides.
    catalogue_range : Any
        Fallback range from the catalogue.
    fields : Sequence[Any]
        Plotted fields used to compute a shared data range when unpinned.
    symmetric : bool
        If True, centre a data-derived range symmetrically around zero.

    Returns
    -------
    Any
        Resolved ``[vmin, vmax]`` range.
    """
    rng = _pick(override, var)
    if rng == "auto":
        rng = None
    elif not _is_set(rng):
        rng = catalogue_range
    if not _is_set(rng):
        return _shared_range(fields, symmetric=symmetric)
    return rng


def resolve_styles(
    bundles: Iterable[dict[str, Any] | None],
    var: str,
    kind: str,
    *,
    vminmax: Any = None,
    vminmax_bias: Any = None,
    cmap: Any = None,
    cmap_bias: Any = None,
    raw_symmetric: bool = False,
) -> dict[str, tuple[Any, Any, Any]]:
    """
    Resolve colour scales and colormaps for one variable's panels.

    Applies explicit precedence: caller override > catalogue > shared data range.

    Parameters
    ----------
    bundles : Iterable[dict[str, Any] | None]
        Metric bundles drawn for this variable.
    var : str
        Variable name.
    kind : str
        Model panel kind (``"raw"``, ``"bias"``, or ``"relbias"``).
    vminmax : Any, optional
        Explicit range override (or ``"auto"``) for raw/truth panels.
    vminmax_bias : Any, optional
        Explicit range override (or ``"auto"``) for error panels.
    cmap : Any, optional
        Explicit colormap override for raw/truth panels.
    cmap_bias : Any, optional
        Explicit colormap override for error panels.
    raw_symmetric : bool, default False
        Centre data-derived raw ranges on zero (used for signal maps).

    Returns
    -------
    dict[str, tuple[Any, Any, Any]]
        Mapping of panel kind to ``(colormap, vminmax, units)``.
    """
    valid_bundles = [b for b in bundles if b is not None]
    if not valid_bundles:
        return {}
    first = valid_bundles[0]

    raw_rng = _resolve_color_range(
        vminmax,
        var,
        first["vminmax"],
        [b["fields"].get(k) for b in valid_bundles for k in ("targ", "raw")],
        symmetric=raw_symmetric,
    )
    raw_style = (
        plt.get_cmap(_pick(cmap, var) or first["cmap"]),
        raw_rng,
        first["units"],
    )
    styles: dict[str, tuple[Any, Any, Any]] = {"raw": raw_style, "targ": raw_style}

    if kind != "raw":
        cat_bias = [None, None] if kind == "relbias" else first["vminmax_bias"]
        bias_rng = _resolve_color_range(
            vminmax_bias,
            var,
            cat_bias,
            [b["fields"].get(kind) for b in valid_bundles],
            symmetric=True,
        )
        styles[kind] = (
            plt.get_cmap(_pick(cmap_bias, var) or first["cmap_bias"]),
            bias_rng,
            "%" if kind == "relbias" else first["units"],
        )
    return styles


def _panel(info, kind, title, styles, cbar=None):
    """One panel tuple for :func:`_draw`, or a blank when the field is missing."""
    if info is None or info["fields"].get(kind) is None or kind not in styles:
        return BLANK
    cmap, vminmax, units = styles[kind]
    return (
        info["fields"][kind],
        info["lat"],
        info["lon"],
        title,
        units if cbar else None,
        cmap,
        vminmax,
    )


BLANK = (None, None, None, None, None, None, [None, None])


def _draw(panels, out_dir, filename, figtitle, ncols, nrows, panel_size=2.6):
    """Send an assembled panel list to the matrix renderer.

    ``panels`` is a list of ``(field, lat, lon, title, cbar_title, cmap,
    vminmax)`` tuples in row-major order; a panel whose field is None is drawn
    as an empty cell. ``nrows`` is a minimum -- it grows if the panels need more
    rows, so a caller's default can never silently drop a model or a variable.
    ``panel_size`` is the height of one map in inches: every panel carries its
    own colourbar, so too small a value makes the next row's title collide with
    it.
    """
    needed = -(-len(panels) // ncols)  # ceil
    nrows = max(nrows or 0, needed)

    os.makedirs(out_dir, exist_ok=True)
    return plot_map_matrix_pcolormesh(
        [p[2] for p in panels],
        [p[1] for p in panels],
        [p[0] for p in panels],
        ncols=ncols,
        nrows=nrows,
        vminmax=[p[6] for p in panels],
        filepath=os.path.join(out_dir, filename + ".png"),
        title_list=[p[3] for p in panels],
        cbartitle_list=[p[4] for p in panels],
        color_map_list=[p[5] for p in panels],
        figwidth=None,
        figheight=None,
        panel_size=panel_size,
        title_fs=None,
        figtitle=figtitle,
    )


def _figure_title(title, name, metric_title, kind, season, experiment_info):
    """Default figure title: '<metric> [bias] <season> - <name> <experiment>'."""
    if title is not None:
        return title
    what = metric_title if kind == "raw" else f"{metric_title} {kind}"
    if season is not None:
        what = f"{what} {season}"
    title = f"{what} - {name}"
    if experiment_info is not None:
        title = f"{title} {experiment_info}"
    return title


@dataclass(frozen=True)
class _MapRenderOptions:
    """Optional layout and color-scale settings shared by map renderers."""

    experiment_info: str | None = None
    title: str | None = None
    filename: str | None = None
    ncols: int | None = None
    nrows: int | None = None
    panel_size: float = 2.6
    vminmax: Any = None
    vminmax_bias: Any = None
    cmap: Any = None
    cmap_bias: Any = None
    raw_symmetric: bool = False


def _extract_render_options(
    caller: str,
    kwargs: dict[str, Any],
) -> _MapRenderOptions:
    """
    Pop shared map-rendering keyword arguments into a typed options object.

    Parameters
    ----------
    caller : str
        Public function name for error reporting on unknown keywords.
    kwargs : dict[str, Any]
        Keyword dictionary passed by the caller.

    Returns
    -------
    _MapRenderOptions
        Parsed layout and color-scale options.
    """
    opts = _MapRenderOptions(
        experiment_info=kwargs.pop("experiment_info", None),
        title=kwargs.pop("title", None),
        filename=kwargs.pop("filename", None),
        ncols=kwargs.pop("ncols", None),
        nrows=kwargs.pop("nrows", None),
        panel_size=float(kwargs.pop("panel_size", 2.6)),
        vminmax=kwargs.pop("vminmax", None),
        vminmax_bias=kwargs.pop("vminmax_bias", None),
        cmap=kwargs.pop("cmap", None),
        cmap_bias=kwargs.pop("cmap_bias", None),
        raw_symmetric=bool(kwargs.pop("raw_symmetric", False)),
    )
    if kwargs:
        raise TypeError(
            f"{caller}() got unexpected keyword arguments: {sorted(kwargs)}"
        )
    return opts


def _resolve_validated_models(
    per_model: Mapping[str, Any],
    models: Iterable[str] | None,
    kind: str,
) -> list[str]:
    """
    Validate ``kind`` and return ordered model labels present in ``per_model``.

    Parameters
    ----------
    per_model : Mapping[str, Any]
        Pre-read model bundles.
    models : Iterable[str] | None
        Optional explicit model ordering.
    kind : str
        Requested panel kind.

    Returns
    -------
    list[str]
        Filtered list of model labels.
    """
    if kind not in PANEL_KINDS:
        raise ValueError(f"kind must be one of {PANEL_KINDS}, got {kind!r}.")
    return [m for m in (models if models is not None else per_model) if m in per_model]


def render_multivar_maps(
    per_model: Mapping[str, Mapping[str, dict[str, Any]]],
    truth: Mapping[str, dict[str, Any] | None] | None,
    out_dir: str,
    *,
    variables: Iterable[str],
    models: Iterable[str] | None = None,
    metric: str = "mean",
    kind: str = "raw",
    season: str | None = "annual",
    member_num: int = 0,
    **kwargs: Any,
) -> str:
    """
    Render one index across variables (columns) and models (rows).

    The grid is ``(1 + N models) x len(variables)``: the truth occupies the top
    row when ``truth`` is given, and each model row shows ``kind``.

    Parameters
    ----------
    per_model : Mapping[str, Mapping[str, dict[str, Any]]]
        ``{label: {var: bundle}}``.
    truth : Mapping[str, dict[str, Any] | None] | None
        ``{var: bundle}`` for the top row, or ``None`` to omit it.
    out_dir : str
        Output directory (created if missing).
    variables : Iterable[str]
        Column order.
    models : Iterable[str] | None, optional
        Row order; defaults to the order of ``per_model``.
    metric : str, default "mean"
        Metric key for title and default filename.
    kind : str, default "raw"
        Model panel kind (``"raw"``, ``"bias"``, or ``"relbias"``).
    season : str | None, default "annual"
        Season label for title and default filename.
    member_num : int, default 0
        Member index for default filename suffix.
    **kwargs : Any
        Optional layout/style keywords: ``experiment_info``, ``title``,
        ``filename``, ``ncols``, ``nrows``, ``panel_size``, ``vminmax``,
        ``vminmax_bias``, ``cmap``, ``cmap_bias``, ``raw_symmetric``.

    Returns
    -------
    str
        Path of the PNG written.
    """
    opts = _extract_render_options("render_multivar_maps", dict(kwargs))
    var_list = list(variables)
    model_list = _resolve_validated_models(per_model, models, kind)
    if not var_list or not model_list:
        raise ValueError("nothing to plot: need at least one variable and one model.")

    any_info = next(
        (
            per_model[m][v]
            for m in model_list
            for v in var_list
            if per_model[m].get(v) is not None
        ),
        None,
    )
    first_info = (truth or {}).get(var_list[0]) or any_info or {}
    metric_title = first_info.get("title", metric)

    styles = {
        var: resolve_styles(
            [(truth or {}).get(var)] + [per_model[m].get(var) for m in model_list],
            var,
            kind,
            vminmax=opts.vminmax,
            vminmax_bias=opts.vminmax_bias,
            cmap=opts.cmap,
            cmap_bias=opts.cmap_bias,
            raw_symmetric=opts.raw_symmetric,
        )
        for var in var_list
    }

    panels: list[Any] = []
    if truth is not None:
        panels.extend(
            _panel(truth.get(var), "targ", f"Truth: {var}", styles[var])
            for var in var_list
        )
    for i, model in enumerate(model_list):
        last = i == len(model_list) - 1
        label = model if kind == "raw" else f"{kind}: {model}"
        panels.extend(
            _panel(
                per_model[model].get(var),
                kind,
                f"{label}: {var}",
                styles[var],
                cbar=last,
            )
            for var in var_list
        )

    name = f"{len(model_list)} models" if len(model_list) > 1 else model_list[0]
    figtitle = _figure_title(
        opts.title, name, metric_title, kind, season, opts.experiment_info
    )
    resolved_fname = opts.filename or (
        f"multivar_maps_{metric}_{kind}"
        f"{_member_tag(member_num)}{_season_suffix(season)}"
    )
    return _draw(
        panels,
        out_dir,
        resolved_fname,
        figtitle,
        opts.ncols or len(var_list),
        opts.nrows,
        opts.panel_size,
    )


def _build_var_map_panels(
    model_list: list[str],
    per_model: Mapping[str, dict[str, Any]],
    truth: dict[str, Any] | None,
    kind: str,
    styles: dict[str, tuple[Any, Any, Any]],
) -> list[Any]:
    """
    Assemble the row-major panel list for a single-variable map figure.

    Parameters
    ----------
    model_list : list[str]
        Ordered model row labels.
    per_model : Mapping[str, dict[str, Any]]
        Pre-read model bundles.
    truth : dict[str, Any] | None
        Optional truth bundle placed at ``(1, 1)``.
    kind : str
        Model panel kind (``"raw"``, ``"bias"``, or ``"relbias"``).
    styles : dict[str, tuple[Any, Any, Any]]
        Resolved color scales and colormaps per panel kind.

    Returns
    -------
    list[Any]
        Ordered list of panel tuples for :func:`_draw`.
    """
    panels: list[Any] = []
    for i, model in enumerate(model_list):
        last = i == len(model_list) - 1
        if truth is not None:
            panels.append(
                _panel(truth, "targ", "Truth", styles, cbar=(len(model_list) == 1))
                if i == 0
                else BLANK
            )
        panels.append(_panel(per_model[model], "raw", model, styles, cbar=last))
        if kind != "raw":
            panels.append(
                _panel(per_model[model], kind, f"{kind}: {model}", styles, cbar=last)
            )
    return panels


def render_var_maps(
    per_model: Mapping[str, dict[str, Any]],
    truth: dict[str, Any] | None,
    var: str,
    out_dir: str,
    *,
    models: Iterable[str] | None = None,
    metric: str = "mean",
    kind: str = "raw",
    season: str | None = "annual",
    member_num: int = 0,
    **kwargs: Any,
) -> str:
    """
    Render one index for one variable, one model per row.

    Column 1 holds the truth at ``(1, 1)`` when ``truth`` is given, column 2
    holds each model's field, and column 3 holds the error when ``kind != "raw"``.

    Parameters
    ----------
    per_model : Mapping[str, dict[str, Any]]
        ``{label: bundle}``.
    truth : dict[str, Any] | None
        Bundle supplying the ``targ`` field for ``(1, 1)``, or ``None``.
    var : str
        Variable being plotted.
    out_dir : str
        Output directory (created if missing).
    models : Iterable[str] | None, optional
        Row order; defaults to the order of ``per_model``.
    metric : str, default "mean"
        Metric key for title and default filename.
    kind : str, default "raw"
        Model panel kind (``"raw"``, ``"bias"``, or ``"relbias"``).
    season : str | None, default "annual"
        Season label for title and default filename.
    member_num : int, default 0
        Member index for default filename suffix.
    **kwargs : Any
        Optional layout/style keywords: ``experiment_info``, ``title``,
        ``filename``, ``ncols``, ``nrows``, ``panel_size``, ``vminmax``,
        ``vminmax_bias``, ``cmap``, ``cmap_bias``, ``raw_symmetric``.

    Returns
    -------
    str
        Path of the PNG written.
    """
    opts = _extract_render_options("render_var_maps", dict(kwargs))
    model_list = _resolve_validated_models(per_model, models, kind)
    if not model_list:
        raise ValueError("per_model holds no models to plot.")

    metric_title = (truth or per_model[model_list[0]] or {}).get("title", metric)
    styles = resolve_styles(
        [truth] + [per_model[m] for m in model_list],
        var,
        kind,
        vminmax=opts.vminmax,
        vminmax_bias=opts.vminmax_bias,
        cmap=opts.cmap,
        cmap_bias=opts.cmap_bias,
        raw_symmetric=opts.raw_symmetric,
    )

    panels = _build_var_map_panels(model_list, per_model, truth, kind, styles)
    default_ncols = (1 if truth is not None else 0) + (1 if kind == "raw" else 2)
    resolved_ncols = default_ncols if opts.ncols is None else opts.ncols
    figtitle = _figure_title(
        opts.title, var, metric_title, kind, season, opts.experiment_info
    )
    resolved_fname = opts.filename or (
        f"var_maps_{var}_{metric}_{kind}"
        f"{_member_tag(member_num)}{_season_suffix(season)}"
    )
    return _draw(
        panels,
        out_dir,
        resolved_fname,
        figtitle,
        resolved_ncols,
        opts.nrows,
        opts.panel_size,
    )


def _read_sources(
    by_label, variables, metric, kinds, member_dim, member_num, latlon_dims
):
    """``{label: {var: bundle}}`` for every source that has metrics on disk."""
    per_model = {}
    for label, base in by_label.items():
        per_var = {}
        for var in variables:
            d = metrics_dir(base, var)
            if not os.path.isdir(d):
                print(f"[maps] skip {label} / {var}: {d} not found")
                continue
            info = read_skill_map_metrics(
                d,
                var,
                metric,
                kinds=kinds,
                member_dim=member_dim,
                member_num=member_num,
                latlon_dims=latlon_dims,
            )
            if info is None:
                print(f"[maps] skip {label} / {var}: no {metric} store in {d}")
                continue
            per_var[var] = info
        if per_var:
            per_model[label] = per_var
    return per_model


def _truth_source(by_label, reference, reference_path):
    """(label, base directory) the truth fields are read from."""
    if reference is not None and reference not in by_label and reference_path is None:
        raise KeyError(
            f"reference model '{reference}' is not one of the labels in paths "
            f"({', '.join(by_label)}); pass reference_path to read the truth "
            "from elsewhere."
        )
    label = reference or next(iter(by_label))
    return label, (reference_path or by_label[label])


def _read_truth_var(
    truth_base: str,
    var: str,
    metric: str,
    member_dim: str | None,
    latlon_dims: tuple[str, str] | None,
) -> dict[str, Any] | None:
    """Truth bundle of ``var`` read from ``truth_base``, or None if it has none."""
    d = metrics_dir(truth_base, var)
    if not os.path.isdir(d):
        return None
    return read_skill_map_metrics(
        d,
        var,
        metric,
        kinds=("targ",),
        member_dim=member_dim,
        latlon_dims=latlon_dims,
    )


def _load_skill_map_data(
    paths: Any,
    variables: Iterable[str],
    metric: str,
    kind: str,
    show_truth: bool,
    reference: str | None,
    reference_path: str | None,
    member_dim: str | None,
    member_num: int,
    latlon_dims: tuple[str, str] | None,
) -> tuple[
    dict[str, str],
    list[str],
    dict[str, dict[str, dict[str, Any]]],
    dict[str, dict[str, Any] | None] | None,
]:
    """
    Load per-model and optional truth bundles for skill diagnostic maps.

    Parameters
    ----------
    paths : Any
        Mapping or sequence of model base directories.
    variables : Iterable[str]
        Variables to load.
    metric : str
        Metric key.
    kind : str
        Panel kind (``"raw"``, ``"bias"``, or ``"relbias"``).
    show_truth : bool
        Whether to load truth fields.
    reference : str | None
        Optional reference label for truth lookup.
    reference_path : str | None
        Optional reference directory override for truth lookup.
    member_dim : str | None
        Ensemble dimension name.
    member_num : int
        Member index (``>= 0``) or negative for ensemble mean.
    latlon_dims : tuple[str, str] | None
        Optional explicit horizontal dimension pair.

    Returns
    -------
    tuple[dict[str, str], list[str], dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, Any] | None] | None]
        Normalised paths, variable list, per-model bundles, and optional truth bundles.
    """
    by_label = normalize_paths(paths)
    var_list = list(variables)
    kinds = ("raw",) if kind == "raw" else ("targ", "raw", kind)
    per_model = _read_sources(
        by_label, var_list, metric, kinds, member_dim, member_num, latlon_dims
    )
    if not per_model:
        print(f"[maps] {metric}: no metrics found -- nothing plotted.")
        return by_label, var_list, {}, None

    truth: dict[str, dict[str, Any] | None] | None = None
    if show_truth:
        _, truth_base = _truth_source(by_label, reference, reference_path)
        truth = {}
        for var in var_list:
            if os.path.isdir(metrics_dir(truth_base, var)):
                truth[var] = _read_truth_var(
                    truth_base, var, metric, member_dim, latlon_dims
                )
    return by_label, var_list, per_model, truth


def plot_multivar_skill_maps(
    paths: Any,
    out: str,
    variables: Iterable[str],
    *,
    metric: str = "mean",
    kind: str = "raw",
    show_truth: bool = True,
    reference: str | None = None,
    reference_path: str | None = None,
    season: str | None = "annual",
    member_dim: str | None = "member",
    member_num: int = 0,
    latlon_dims: tuple[str, str] | None = None,
    **kwargs: Any,
) -> str | None:
    """
    Plot one index across several variables and models as a single figure.

    Convenience wrapper over :func:`read_skill_map_metrics` and
    :func:`render_multivar_maps`.

    Parameters
    ----------
    paths : Any
        ``{label: path}`` mapping or sequence of model base directories.
    out : str
        Output directory for the PNG.
    variables : Iterable[str]
        Variables to plot, one column each.
    metric : str, default "mean"
        Metric key; see :func:`skill_map_indices`.
    kind : str, default "raw"
        Model row panel kind (``"raw"``, ``"bias"``, or ``"relbias"``).
    show_truth : bool, default True
        Whether to draw the truth as the top row.
    reference : str | None, optional
        Label whose store supplies the truth row.
    reference_path : str | None, optional
        Base directory to read the truth from when not in ``paths``.
    season : str | None, default "annual"
        Season label for title and output filename.
    member_dim : str | None, default "member"
        Ensemble dimension name.
    member_num : int, default 0
        Member index or negative for ensemble mean.
    latlon_dims : tuple[str, str] | None, optional
        Optional explicit horizontal dimension pair.
    **kwargs : Any
        Forwarded to :func:`render_multivar_maps`.

    Returns
    -------
    str | None
        Path of the PNG written, or ``None`` when no source had data.
    """
    by_label, var_list, per_model, truth = _load_skill_map_data(
        paths,
        variables,
        metric,
        kind,
        show_truth,
        reference,
        reference_path,
        member_dim,
        member_num,
        latlon_dims,
    )
    if not per_model:
        return None
    return render_multivar_maps(
        per_model,
        truth,
        out,
        variables=var_list,
        models=[m for m in by_label if m in per_model],
        metric=metric,
        kind=kind,
        season=season,
        member_num=member_num,
        **kwargs,
    )


def plot_var_skill_maps(
    paths: Any,
    out: str,
    variables: Iterable[str],
    *,
    metric: str = "mean",
    kind: str = "raw",
    show_truth: bool = True,
    reference: str | None = None,
    reference_path: str | None = None,
    season: str | None = "annual",
    member_dim: str | None = "member",
    member_num: int = 0,
    latlon_dims: tuple[str, str] | None = None,
    **kwargs: Any,
) -> list[str]:
    """
    Plot one index for one variable at a time, one model per row.

    Convenience wrapper over :func:`read_skill_map_metrics` and
    :func:`render_var_maps`.

    Parameters
    ----------
    paths : Any
        ``{label: path}`` mapping or sequence of model base directories.
    out : str
        Output directory for the PNGs.
    variables : Iterable[str]
        Variables to plot (one figure each).
    metric : str, default "mean"
        Metric key; see :func:`skill_map_indices`.
    kind : str, default "raw"
        Model panel kind (``"raw"``, ``"bias"``, or ``"relbias"``).
    show_truth : bool, default True
        Whether to include the truth column.
    reference : str | None, optional
        Label whose store supplies the truth.
    reference_path : str | None, optional
        Base directory to read the truth from when not in ``paths``.
    season : str | None, default "annual"
        Season label for title and output filename.
    member_dim : str | None, default "member"
        Ensemble dimension name.
    member_num : int, default 0
        Member index or negative for ensemble mean.
    latlon_dims : tuple[str, str] | None, optional
        Optional explicit horizontal dimension pair.
    **kwargs : Any
        Forwarded to :func:`render_var_maps`.

    Returns
    -------
    list[str]
        Paths of the PNGs written (one per variable that had data).
    """
    # Truth is read lazily below, one variable at a time and only for variables
    # some model has, so a truth store unsuitable for an unplotted variable (or
    # failing for a later variable) does not stop the figures before it.
    by_label, var_list, per_model, _ = _load_skill_map_data(
        paths,
        variables,
        metric,
        kind,
        False,
        reference,
        reference_path,
        member_dim,
        member_num,
        latlon_dims,
    )
    if not per_model:
        return []
    truth_base = (
        _truth_source(by_label, reference, reference_path)[1] if show_truth else None
    )
    written: list[str] = []
    for var in var_list:
        for_var = {m: v[var] for m, v in per_model.items() if var in v}
        if not for_var:
            continue
        written.append(
            render_var_maps(
                for_var,
                (
                    _read_truth_var(truth_base, var, metric, member_dim, latlon_dims)
                    if truth_base is not None
                    else None
                ),
                var,
                out,
                models=[m for m in by_label if m in for_var],
                metric=metric,
                kind=kind,
                season=season,
                member_num=member_num,
                **kwargs,
            )
        )
    return written


# ============================================================================
# Single-date event figures (read from NetCDF, not from the metric stores)
# ============================================================================
# ml-eval only writes time-reduced diagnostics, so a single day never appears in
# a metrics_*.zarr store. These two entry points therefore read the prediction
# and target NetCDFs directly -- the pre-evaluation eyeball check that catches
# wrong units, spatial artefacts or over-smoothing before any metric is trusted.
# Everything else (the `{label: path}` spec, `kind`, `show_truth`, the layouts,
# the read/render split) is identical to the metric maps above; only `path` now
# points at one source's NetCDF file rather than at a run directory.

# Display ranges for a single day, in the standard units get_units_scale gives.
EVENT_VMINMAX = {
    "pr": [0, 250],  # mm/day
    "tas": [290, 305],  # K
    "tasmax": [290, 305],
    "tasmin": [290, 305],
    "uas": [-10, 10],  # m/s
    "vas": [-10, 10],
    "psl": [1000, 1015],  # hPa
    "hurs": [65, 100],  # %
}
EVENT_CMAP = "hot_r"
EVENT_CMAP_BIAS = "RdBu_r"


def _event_in_canonical_units(
    da: xr.DataArray, full: xr.DataArray, var: str, path: str
) -> xr.Dataset:
    """
    Convert one day's field to the units ``ml-eval`` works in.

    Parameters
    ----------
    da : xr.DataArray
        Field of the selected day.
    full : xr.DataArray
        The whole variable in the file. Its maximum is read only if the units
        label is missing or unrecognised: a single day, e.g. a dry one, may say
        nothing about the units.
    var : str
        Variable name.
    path : str
        File the field was read from, for the messages.

    Returns
    -------
    xr.Dataset
        Dataset holding the converted field under ``var``.
    """
    infer = canonical_units_read_values(var) and not units_label_recognised(
        var, da.attrs.get("units")
    )
    return canonicalize_units(
        da.to_dataset(name=var),
        var,
        max_value=float(full.max()) if infer else None,
        name=f"{path} {var}",
        check_values=infer,
    )


def read_event_fields(
    path,
    var,
    date,
    *,
    key="raw",
    member_dim="member",
    member_num=0,
    latlon_dims=None,
):
    """One source's field for one variable on one date, read from NetCDF.

    The field is converted to the units ``ml-eval`` works in, then to display
    units, so sources stored in different units are drawn alike.

    The event counterpart of :func:`read_skill_map_metrics`: same returned bundle, so
    the same renderers draw it. Depends only on the file's own layout -- no
    directory convention, no metric stores.

    Parameters
    ----------
    path : str
        NetCDF file holding ``var`` on a time axis (a prediction, or the target).
    var : str
        Variable to read.
    date : str
        Date to select, e.g. ``"1983-08-15"``. A partial-string match that
        resolves to a single timestep is accepted (so a file stamped at 12:00
        works), anything ambiguous is an error.
    key : str
        Which slot of the bundle the field lands in -- ``"targ"`` for the truth,
        ``"raw"`` for a model.
    member_dim, member_num, latlon_dims
        As in :func:`read_skill_map_metrics`.

    Returns
    -------
    dict or None
        A bundle shaped like :func:`read_skill_map_metrics`' output, or None when the
        file or the variable is missing.

    Raises
    ------
    ValueError
        If ``date`` does not resolve to exactly one timestep, or the field does
        not reduce to the expected lat/lon dims.
    """
    if not os.path.exists(path):
        return None
    ds = xr.open_dataset(path)
    if var not in ds:
        return None

    da = ds[var].sel(time=date)
    if "time" in da.dims:
        if da.sizes["time"] != 1:
            raise ValueError(
                f"date {date!r} selects {da.sizes['time']} timesteps in {path}; "
                "give a date that resolves to exactly one."
            )
        da = da.isel(time=0, drop=True)

    da = select_member(da, member_dim, 0 if key == "targ" else member_num)
    dims = horizontal_dims(da, latlon_dims)
    check_latlon_field(da, list(dims))

    converted = _event_in_canonical_units(da, ds[var], var, str(path))
    scale, units = get_units_scale(converted, var)
    vminmax = EVENT_VMINMAX.get(var)
    if vminmax is None:
        print(f"WARNING: no display range for {var}; colour scales may not match.")
        vminmax = [None, None]

    lat, lon = plot_coords(ds, da, dims)

    return {
        "fields": {key: converted[var].values * scale},
        "lat": lat,
        "lon": lon,
        "units": units,
        "title": str(date),
        "vminmax": vminmax,
        "cmap": EVENT_CMAP,
        "vminmax_bias": [None, None],
        "cmap_bias": EVENT_CMAP_BIAS,
    }


def _add_event_error(
    info: dict[str, Any] | None,
    truth: dict[str, Any] | None,
    kind: str,
) -> dict[str, Any] | None:
    """
    Populate ``info["fields"][kind]`` with the model's error against ``truth``.

    Parameters
    ----------
    info : dict[str, Any] | None
        Model field bundle.
    truth : dict[str, Any] | None
        Reference truth bundle.
    kind : str
        Requested error kind (``"raw"``, ``"bias"``, or ``"relbias"``).

    Returns
    -------
    dict[str, Any] | None
        Updated model bundle.
    """
    if kind == "raw" or info is None:
        return info
    raw = info["fields"].get("raw")
    targ = None if truth is None else truth["fields"].get("targ")
    if raw is None or targ is None:
        info["fields"][kind] = None
        return info
    info["fields"][kind] = (
        _compute_relbias_field(raw, targ) if kind == "relbias" else raw - targ
    )
    return info


def _read_event_sources(
    by_label, variables, date, truth_by_var, kind, member_dim, member_num, latlon_dims
):
    """``{label: {var: bundle}}`` for every source whose file has the variable."""
    per_model = {}
    for label, path in by_label.items():
        per_var = {}
        for var in variables:
            info = read_event_fields(
                path,
                var,
                date,
                member_dim=member_dim,
                member_num=member_num,
                latlon_dims=latlon_dims,
            )
            if info is None:
                print(f"[event] skip {label} / {var}: not in {path}")
                continue
            per_var[var] = _add_event_error(info, (truth_by_var or {}).get(var), kind)
        if per_var:
            per_model[label] = per_var
    return per_model


def _read_event_truth(
    by_label, variables, date, reference, reference_path, member_dim, latlon_dims
):
    """``{var: bundle}`` holding the ``targ`` field of each variable."""
    _, base = _truth_source(by_label, reference, reference_path)
    truth = {}
    for var in variables:
        info = read_event_fields(
            base,
            var,
            date,
            key="targ",
            member_dim=member_dim,
            latlon_dims=latlon_dims,
        )
        if info is not None:
            truth[var] = info
    return truth


def _load_event_map_data(
    paths: Any,
    variables: Iterable[str],
    date: str,
    kind: str,
    show_truth: bool,
    reference: str | None,
    reference_path: str | None,
    member_dim: str | None,
    member_num: int,
    latlon_dims: tuple[str, str] | None,
) -> tuple[
    dict[str, str],
    list[str],
    dict[str, dict[str, dict[str, Any]]],
    dict[str, dict[str, Any]] | None,
]:
    """
    Load single-date event fields and optional truth bundles from NetCDF paths.

    Parameters
    ----------
    paths : Any
        Mapping or sequence of NetCDF file paths.
    variables : Iterable[str]
        Variables to read.
    date : str
        Date string resolving to a single timestep.
    kind : str
        Panel kind (``"raw"``, ``"bias"``, or ``"relbias"``).
    show_truth : bool
        Whether the truth will be plotted.
    reference : str | None
        Optional truth source label.
    reference_path : str | None
        Optional explicit NetCDF path for truth.
    member_dim : str | None
        Ensemble dimension name.
    member_num : int
        Member index or negative for ensemble mean.
    latlon_dims : tuple[str, str] | None
        Optional explicit horizontal dimension pair.

    Returns
    -------
    tuple[dict[str, str], list[str], dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, Any]] | None]
        Normalised paths, variable list, per-model bundles, and optional truth bundles.
    """
    by_label = normalize_paths(paths)
    var_list = list(variables)
    truth = (
        _read_event_truth(
            by_label,
            var_list,
            date,
            reference,
            reference_path,
            member_dim,
            latlon_dims,
        )
        if show_truth or kind != "raw"
        else None
    )
    per_model = _read_event_sources(
        by_label, var_list, date, truth, kind, member_dim, member_num, latlon_dims
    )
    if not per_model:
        print(f"[event] {date}: nothing to plot.")
    return by_label, var_list, per_model, truth


def plot_multivar_event_maps(
    paths: Any,
    out: str,
    variables: Iterable[str],
    date: str,
    *,
    kind: str = "raw",
    show_truth: bool = True,
    reference: str | None = None,
    reference_path: str | None = None,
    member_dim: str | None = "member",
    member_num: int = 0,
    latlon_dims: tuple[str, str] | None = None,
    **kwargs: Any,
) -> str | None:
    """
    Plot one date across several variables and models as a single figure.

    Parameters
    ----------
    paths : Any
        ``{label: path}`` mapping or sequence of NetCDF file paths.
    out : str
        Output directory for the PNG.
    variables : Iterable[str]
        Variables to plot, one column each.
    date : str
        Date string resolving to a single timestep.
    kind : str, default "raw"
        Model row panel kind (``"raw"``, ``"bias"``, or ``"relbias"``).
    show_truth : bool, default True
        Whether to draw the truth as the top row.
    reference : str | None, optional
        Label of the truth source.
    reference_path : str | None, optional
        Explicit NetCDF path for the truth.
    member_dim : str | None, default "member"
        Ensemble dimension name.
    member_num : int, default 0
        Member index or negative for ensemble mean.
    latlon_dims : tuple[str, str] | None, optional
        Optional explicit horizontal dimension pair.
    **kwargs : Any
        Forwarded to :func:`render_multivar_maps`.

    Returns
    -------
    str | None
        Path of the PNG written, or ``None`` when no source had data.
    """
    by_label, var_list, per_model, truth = _load_event_map_data(
        paths,
        variables,
        date,
        kind,
        show_truth,
        reference,
        reference_path,
        member_dim,
        member_num,
        latlon_dims,
    )
    if not per_model:
        return None
    kwargs.setdefault(
        "filename", f"multivar_event_{date}_{kind}{_member_tag(member_num)}"
    )
    return render_multivar_maps(
        per_model,
        truth if show_truth else None,
        out,
        variables=var_list,
        models=[m for m in by_label if m in per_model],
        metric=str(date),
        kind=kind,
        season=None,
        member_num=member_num,
        **kwargs,
    )


def plot_var_event_maps(
    paths: Any,
    out: str,
    variables: Iterable[str],
    date: str,
    *,
    kind: str = "raw",
    show_truth: bool = True,
    reference: str | None = None,
    reference_path: str | None = None,
    member_dim: str | None = "member",
    member_num: int = 0,
    latlon_dims: tuple[str, str] | None = None,
    **kwargs: Any,
) -> list[str]:
    """
    Plot one date for one variable at a time, one model per row.

    Parameters
    ----------
    paths : Any
        ``{label: path}`` mapping or sequence of NetCDF file paths.
    out : str
        Output directory for the PNGs.
    variables : Iterable[str]
        Variables to plot (one figure each).
    date : str
        Date string resolving to a single timestep.
    kind : str, default "raw"
        Model panel kind (``"raw"``, ``"bias"``, or ``"relbias"``).
    show_truth : bool, default True
        Whether to include the truth column.
    reference : str | None, optional
        Label of the truth source.
    reference_path : str | None, optional
        Explicit NetCDF path for the truth.
    member_dim : str | None, default "member"
        Ensemble dimension name.
    member_num : int, default 0
        Member index or negative for ensemble mean.
    latlon_dims : tuple[str, str] | None, optional
        Optional explicit horizontal dimension pair.
    **kwargs : Any
        Forwarded to :func:`render_var_maps`.

    Returns
    -------
    list[str]
        Paths of the PNGs written (one per variable that had data).
    """
    by_label, var_list, per_model, truth = _load_event_map_data(
        paths,
        variables,
        date,
        kind,
        show_truth,
        reference,
        reference_path,
        member_dim,
        member_num,
        latlon_dims,
    )
    if not per_model:
        return []

    override = kwargs.pop("filename", None)
    if override is not None and len(var_list) > 1:
        print("[event] filename ignored: one figure per variable is written.")
        override = None

    written: list[str] = []
    for var in var_list:
        for_var = {m: v[var] for m, v in per_model.items() if var in v}
        if not for_var:
            continue
        written.append(
            render_var_maps(
                for_var,
                (truth or {}).get(var) if show_truth else None,
                var,
                out,
                models=[m for m in by_label if m in for_var],
                metric=str(date),
                kind=kind,
                season=None,
                member_num=member_num,
                filename=override
                or f"var_event_{var}_{date}_{kind}{_member_tag(member_num)}",
                **kwargs,
            )
        )
    return written


# ============================================================================
# Climate-change-signal maps (read from the `ml-eval signal` stores)
# ============================================================================
# The signal twins of plot_var_skill_maps / plot_multivar_skill_maps. Same
# layouts, same renderers, same {label: path} spec -- but a different store and
# two contract changes that make them separate entry points rather than a flag:
#
#   * the truth is the RCM's OWN signal, which lives in its own run directory,
#     so `reference_path` is required (as it is for the signal scorecards);
#     `ml-eval signal` writes no targ_/pred_ pair inside a model's bundle;
#   * the error panel is DERIVED here (model delta - RCM delta), where the skill
#     maps read a bias_ field ml-eval already computed.
#
# `ml-eval signal` canonicalises units before computing (the same reason
# plot_var_series applies no scaling), so these readers convert nothing: pass
# `units=` for the colourbar label. ``reldelta`` is stored as a fraction and is
# multiplied by 100 for display, matching the signal scorecards.

SIGNAL_STORE = "metrics_signal_field.zarr"
SIGNAL_QUANTITIES = ("delta", "reldelta")

# index -> (label, variable it belongs to or None), mirroring METRIC_INFO.
SIGNAL_INDEX_INFO = {
    "mean": ("Mean", None),
    "p01": ("P01", None),
    "p99": ("P99", None),
    "r01": ("Wet-day frequency", "pr"),
    "sdii": ("SDII", "pr"),
    "rx1day": ("RX1day", "pr"),
}
# what `ml-eval signal` actually stores per variable
_SIGNAL_INDICES = {"pr": ["r01", "sdii", "rx1day"]}
_SIGNAL_INDICES_DEFAULT = ["mean", "p01", "p99"]


def signal_map_indices(var=None):
    """Index keys `ml-eval signal` stores, optionally for one variable.

    The signal twin of :func:`skill_map_indices`. Note the spellings differ from
    the fast track: the annual maximum is ``rx1day`` here and ``max1day`` there,
    and the low percentile is ``p01`` rather than ``p1``.
    """
    if var is None:
        return list(SIGNAL_INDEX_INFO)
    return list(_SIGNAL_INDICES.get(var, _SIGNAL_INDICES_DEFAULT))


def read_signal_map_metrics(
    metrics_dir,
    var,
    index="mean",
    *,
    quantity="delta",
    key="raw",
    units=None,
    latlon_dims=None,
):
    """One source's climate-change-signal map for one variable and index.

    Reads ``<quantity>_<index>_field`` from ``metrics_signal_field.zarr`` -- the
    change between the future and historical periods that ``ml-eval signal``
    computed for this source against its *own* baseline. Depends only on
    ml-eval's output format; no directory-layout assumptions.

    Parameters
    ----------
    metrics_dir : str
        Directory holding the store (e.g. ``<path>/<var>``).
    var : str
        Variable the signal describes -- used for the index check and the
        diverging colormap.
    index : str
        Index key; see :func:`signal_map_indices`.
    quantity : {"delta", "reldelta"}
        Absolute change (data units) or relative change. ``reldelta`` is stored
        as a fraction and returned as a percentage.
    key : str
        Bundle slot: ``"targ"`` for the RCM truth, ``"raw"`` for a model.
    units : str, optional
        Colourbar label for ``delta``; ignored for ``reldelta`` (always ``%``).
    latlon_dims : tuple of str, optional
        Horizontal dims; None auto-detects (see :func:`horizontal_dims`).

    Returns
    -------
    dict or None
        A bundle shaped like :func:`read_skill_map_metrics`' output, or None
        when the store or the diagnostic is missing.

    Raises
    ------
    ValueError
        If ``quantity`` is unknown, or ``index`` belongs to another variable.
    """
    if quantity not in SIGNAL_QUANTITIES:
        raise ValueError(
            f"quantity must be one of {SIGNAL_QUANTITIES}, got {quantity!r}."
        )
    try:
        label, var_specific = SIGNAL_INDEX_INFO[index]
    except KeyError:
        raise ValueError(
            f"unknown index {index!r}; available: {', '.join(SIGNAL_INDEX_INFO)}"
        ) from None
    if var_specific is not None and var != var_specific:
        raise ValueError(
            f"Index {index} only suitable for variable {var_specific}, "
            f"but variable loaded is {var}"
        )

    store = os.path.join(metrics_dir, SIGNAL_STORE)
    if not os.path.isdir(store):
        return None
    ds = xr.open_zarr(store)
    try:
        da = ds["value"].sel(diagnostic=f"{quantity}_{index}_field").load()
    except KeyError:
        return None

    dims = horizontal_dims(da, latlon_dims)
    check_latlon_field(da, list(dims))
    lat, lon = plot_coords(ds, da, dims)

    # a fraction on disk, a percentage on the colourbar (as in the scorecards)
    scale = 100.0 if quantity == "reldelta" else 1.0
    shown = "%" if quantity == "reldelta" else (units or "")

    # A change straddles zero, so both the signal and its error are diverging.
    cmap = "BrBG" if var == "pr" else "RdBu_r"
    return {
        "fields": {key: da.values * scale},
        "lat": lat,
        "lon": lon,
        "units": shown,
        "title": f"{label} {quantity}",
        "vminmax": [None, None],
        "cmap": cmap,
        "vminmax_bias": [None, None],
        "cmap_bias": cmap,
    }


def _read_signal_sources(
    by_label, variables, index_of, quantity, kind, truth_by_var, units, latlon_dims
):
    """``{label: {var: bundle}}``, each with the signal and (if asked) its error."""
    per_model = {}
    for label, base in by_label.items():
        per_var = {}
        for var in variables:
            d = metrics_dir(base, var)
            if not os.path.isdir(d):
                print(f"[signal-maps] skip {label} / {var}: {d} not found")
                continue
            info = read_signal_map_metrics(
                d,
                var,
                index_of[var],
                quantity=quantity,
                units=(units or {}).get(var),
                latlon_dims=latlon_dims,
            )
            if info is None:
                print(f"[signal-maps] skip {label} / {var}: no signal store in {d}")
                continue
            # the error against the RCM's own signal, derived exactly as the
            # event maps derive theirs
            per_var[var] = _add_event_error(info, (truth_by_var or {}).get(var), kind)
        if per_var:
            per_model[label] = per_var
    return per_model


def _read_signal_truth(
    by_label,
    variables,
    index_of,
    quantity,
    reference,
    reference_path,
    units,
    latlon_dims,
):
    """``{var: bundle}`` holding the RCM's own signal."""
    _, base = _truth_source(by_label, reference, reference_path)
    truth = {}
    for var in variables:
        d = metrics_dir(base, var)
        if not os.path.isdir(d):
            continue
        info = read_signal_map_metrics(
            d,
            var,
            index_of[var],
            quantity=quantity,
            key="targ",
            units=(units or {}).get(var),
            latlon_dims=latlon_dims,
        )
        if info is not None:
            truth[var] = info
    return truth


def _signal_indices_for(variables, index):
    """``{var: index}``: one index for all, or a per-variable mapping."""
    out = {}
    for var in variables:
        chosen = index.get(var) if isinstance(index, dict) else index
        out[var] = chosen or signal_map_indices(var)[0]
    return out


def _load_signal_map_data(
    paths: Any,
    variables: Iterable[str],
    index: str | Mapping[str, str] | None,
    quantity: str,
    kind: str,
    show_truth: bool,
    reference: str | None,
    reference_path: str | None,
    units: Mapping[str, str] | None,
    latlon_dims: tuple[str, str] | None,
) -> tuple[
    dict[str, str],
    list[str],
    dict[str, str],
    dict[str, dict[str, dict[str, Any]]],
    dict[str, dict[str, Any]] | None,
]:
    """
    Validate options and load per-model and reference climate-change-signal maps.

    Parameters
    ----------
    paths : Any
        Mapping or sequence of signal run directories.
    variables : Iterable[str]
        Variables to load.
    index : str | Mapping[str, str] | None
        Index key or per-variable mapping of index keys.
    quantity : str
        Signal quantity (``"delta"`` or ``"reldelta"``).
    kind : str
        Panel kind (``"raw"`` or ``"bias"``).
    show_truth : bool
        Whether the truth will be plotted.
    reference : str | None
        Reference source label.
    reference_path : str | None
        Reference directory path.
    units : Mapping[str, str] | None
        Optional per-variable display unit labels.
    latlon_dims : tuple[str, str] | None
        Optional explicit horizontal dimension pair.

    Returns
    -------
    tuple[dict[str, str], list[str], dict[str, str], dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, Any]] | None]
        Normalised paths, variable list, index map, per-model bundles, and optional truth.
    """
    if kind not in ("raw", "bias"):
        raise ValueError(f"kind must be 'raw' or 'bias' for signal maps, got {kind!r}.")
    by_label = normalize_paths(paths)
    var_list = list(variables)
    index_of = _signal_indices_for(var_list, index)
    truth = (
        _read_signal_truth(
            by_label,
            var_list,
            index_of,
            quantity,
            reference,
            reference_path,
            units,
            latlon_dims,
        )
        if show_truth or kind != "raw"
        else None
    )
    per_model = _read_signal_sources(
        by_label, var_list, index_of, quantity, kind, truth, units, latlon_dims
    )
    if not per_model:
        print(f"[signal-maps] {quantity}: no metrics found -- nothing plotted.")
    return by_label, var_list, index_of, per_model, truth


def plot_var_signal_maps(
    paths: Any,
    out: str,
    variables: Iterable[str],
    *,
    index: str | Mapping[str, str] | None = None,
    quantity: str = "delta",
    kind: str = "raw",
    show_truth: bool = True,
    reference: str | None = None,
    reference_path: str | None = None,
    season: str | None = "annual",
    units: Mapping[str, str] | None = None,
    latlon_dims: tuple[str, str] | None = None,
    **kwargs: Any,
) -> list[str]:
    """
    Map one index's climate-change signal for one variable at a time.

    Parameters
    ----------
    paths : Any
        ``{label: path}`` mapping or sequence of signal run directories.
    out : str
        Output directory for the PNGs.
    variables : Iterable[str]
        Variables to plot (one figure each).
    index : str | Mapping[str, str] | None, optional
        Index key or per-variable mapping.
    quantity : str, default "delta"
        Signal quantity (``"delta"`` or ``"reldelta"``).
    kind : str, default "raw"
        Panel kind (``"raw"`` or ``"bias"``).
    show_truth : bool, default True
        Whether to draw the reference signal column.
    reference : str | None, optional
        Reference label.
    reference_path : str | None, optional
        Reference run base directory.
    season : str | None, default "annual"
        Season label for title and output filename.
    units : Mapping[str, str] | None, optional
        Per-variable colourbar unit labels for ``quantity="delta"``.
    latlon_dims : tuple[str, str] | None, optional
        Optional explicit horizontal dimension pair.
    **kwargs : Any
        Forwarded to :func:`render_var_maps`.

    Returns
    -------
    list[str]
        Paths of the PNGs written (one per variable that had data).
    """
    by_label, var_list, index_of, per_model, truth = _load_signal_map_data(
        paths,
        variables,
        index,
        quantity,
        kind,
        show_truth,
        reference,
        reference_path,
        units,
        latlon_dims,
    )
    if not per_model:
        return []

    written: list[str] = []
    for var in var_list:
        for_var = {m: v[var] for m, v in per_model.items() if var in v}
        if not for_var:
            continue
        written.append(
            render_var_maps(
                for_var,
                (truth or {}).get(var) if show_truth else None,
                var,
                out,
                models=[m for m in by_label if m in for_var],
                metric=f"{index_of[var]}_{quantity}",
                kind=kind,
                season=season,
                raw_symmetric=True,
                filename=(
                    f"var_signal_maps_{var}_{index_of[var]}_{quantity}_{kind}"
                    f"{_season_suffix(season)}"
                ),
                **kwargs,
            )
        )
    return written


def plot_multivar_signal_maps(
    paths: Any,
    out: str,
    variables: Iterable[str],
    *,
    index: str | Mapping[str, str] | None = None,
    quantity: str = "delta",
    kind: str = "raw",
    show_truth: bool = True,
    reference: str | None = None,
    reference_path: str | None = None,
    season: str | None = "annual",
    units: Mapping[str, str] | None = None,
    latlon_dims: tuple[str, str] | None = None,
    **kwargs: Any,
) -> str | None:
    """
    Map one index's climate-change signal across variables and models.

    Parameters
    ----------
    paths : Any
        ``{label: path}`` mapping or sequence of signal run directories.
    out : str
        Output directory for the PNG.
    variables : Iterable[str]
        Variables to plot (one column each).
    index : str | Mapping[str, str] | None, optional
        Index key or per-variable mapping.
    quantity : str, default "delta"
        Signal quantity (``"delta"`` or ``"reldelta"``).
    kind : str, default "raw"
        Panel kind (``"raw"`` or ``"bias"``).
    show_truth : bool, default True
        Whether to draw the reference signal as the top row.
    reference : str | None, optional
        Reference label.
    reference_path : str | None, optional
        Reference run base directory.
    season : str | None, default "annual"
        Season label for title and output filename.
    units : Mapping[str, str] | None, optional
        Per-variable colourbar unit labels for ``quantity="delta"``.
    latlon_dims : tuple[str, str] | None, optional
        Optional explicit horizontal dimension pair.
    **kwargs : Any
        Forwarded to :func:`render_multivar_maps`.

    Returns
    -------
    str | None
        Path of the PNG written, or ``None`` when no source had data.
    """
    by_label, var_list, index_of, per_model, truth = _load_signal_map_data(
        paths,
        variables,
        index,
        quantity,
        kind,
        show_truth,
        reference,
        reference_path,
        units,
        latlon_dims,
    )
    if not per_model:
        return None

    tag = "-".join(index_of[v] for v in var_list)
    return render_multivar_maps(
        per_model,
        truth if show_truth else None,
        out,
        variables=var_list,
        models=[m for m in by_label if m in per_model],
        metric=f"{tag}_{quantity}",
        kind=kind,
        season=season,
        raw_symmetric=True,
        filename=f"multivar_signal_maps_{tag}_{quantity}_{kind}{_season_suffix(season)}",
        **kwargs,
    )
