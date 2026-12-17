# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

"""
Interannual *time-series* panel for ML RCM emulators.

One figure, one panel: a single variable and a single index, one line per source,
each year a single value -- read from the ``metrics_signal_series.zarr`` bundles
an ``ml-eval signal`` call writes. It is the time-resolved companion of the
scorecards: those collapse a run to scalars, this one keeps the ``year`` axis
``ml-eval signal`` already stores.

Each ``ml-eval signal`` run writes, per index, the raw annual spatial-mean
series over its two periods concatenated on one ``year`` axis
(``<index>_series``, see ``ml_evaluation.evaluation.signal._annual_series``), so
the historical and future stretches of one run come out of a single store. Years
that are not contiguous are drawn as separate line segments rather than joined
across the gap.

Two quantities, chosen with ``baseline``:

    values          (``baseline=None``) -- the index itself, in data units
    signal/anomaly  (``baseline=(y0, y1)``) -- each source minus *its own* mean
                    over the baseline years, i.e. the climate-change signal with
                    each source's own bias removed

When the baseline period lives in a *different* run directory than the one being
plotted (a separate historical evaluation, say), pass ``baseline_paths`` -- those
series are merged onto the same year axis before the baseline mean is taken, so
the baseline years are both subtracted *and* drawn.

Locating the data
-----------------
As in ``plot_hexagon``, sources come from an explicit ``{label: path}`` spec and
one variable's stores are read from ``<path>/<var>/``. Nothing is searched.
``season`` is a label for the title and the file name only.

Public API
----------
series_indices(var)
    The index keys ``ml-eval signal`` writes a series for, in plotting order.
read_series(metrics_dir, index)
    ``(years, values)`` for one ``ml-eval signal --output`` directory. Depends
    only on ml-eval's output format -- layout-agnostic.
render_series(per_source, var, index, out_dir, *, models, reference, driver, ...)
    Render the panel from precomputed ``{label: (years, values)}``.
plot_var_series(paths, out, var, index, *, reference, driver, baseline, ...)
    Read + render: one PNG for one (variable, index).

Example
-------
    from ml_evaluation.viz.plot_var_series import plot_var_series
    plot_var_series(
        {
            "RCM truth":   "/.../rcm/CNRM-ALADIN63_CNRM-CM5_2041-2060/annual",
            "UNet-single": "/.../UNET-SINGLE_..._2041-2060/annual",
            "ResDiff":     "/.../RESDIFF600_..._2041-2060/annual",
        },
        "/.../FIGURES/series",
        "tasmax",
        "mean",
        reference="RCM truth",
        baseline=(1981, 2000),
        units="K",
    )
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ml_evaluation.viz.plot_hexagon import metrics_dir, normalize_paths
from ml_evaluation.viz.plot_multivar_signal_scorecard import (
    INDEX_LABEL,
    signal_indices,
)

SERIES_STORE = "metrics_signal_series.zarr"

# Categorical line colours, assigned in this fixed order and never cycled: a
# source keeps its colour whatever else is on the panel. The reference (RCM
# truth) and the driver (GCM) are drawn in ink, not in a categorical hue -- they
# are not "one more model".
SERIES_COLORS = (
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
)
REFERENCE_STYLE = {"color": "black", "lw": 2.4, "ls": "-", "zorder": 5}
DRIVER_STYLE = {"color": "0.45", "lw": 1.8, "ls": "--", "zorder": 4}
MODEL_STYLE = {"lw": 1.6, "ls": "-", "zorder": 3}
# A *variant* of a plotted source -- the same emulator under the other boundary
# framework, say -- reuses its base's colour and is dashed, so the pair reads as
# one model in two experiments rather than as two unrelated models.
VARIANT_STYLE = {"ls": "--", "lw": 1.4}


def series_indices(var: str) -> list[str]:
    """The index keys ``ml-eval signal`` writes a series for, in plotting order.

    mean/P01/P99 for non-precip variables, R01/SDII/RX1day for precip -- the same
    catalog the signal scorecards use, so a series can be drawn for any index
    those figures score.
    """
    return [k for k, _ in signal_indices(var)]


def _check_index(var: str, index: str | None) -> str:
    """Validate ``index`` against what ml-eval stores for ``var`` (None -> first)."""
    available = series_indices(var)
    if index is None:
        return available[0]
    if index not in available:
        raise ValueError(
            f"index '{index}' is not stored for '{var}'; ml-eval signal writes "
            f"{available} for this variable."
        )
    return index


def read_series(metrics_dir: str, index: str) -> tuple[np.ndarray, np.ndarray]:
    """Annual series of one index from an ``ml-eval signal --output`` directory.

    ``metrics_dir`` holds the ``metrics_signal_series.zarr`` store written by a
    single ``ml-eval signal`` call, whose ``value`` array is stacked along
    ``diagnostic`` and indexed by ``year``.

    Returns ``(years, values)`` sorted by year, both empty when the store or the
    diagnostic is missing. Depends only on ml-eval's output format -- no
    directory-layout assumptions.
    """
    return read_diagnostic(metrics_dir, f"{index}_series")


def read_diagnostic(metrics_dir: str, diagnostic: str):
    """One diagnostic of ``metrics_signal_series.zarr``, by its exact name.

    ``(years, values)`` sorted by year, both empty when the store or the
    diagnostic is missing. :func:`read_series` is the by-index wrapper; the
    ensemble-spread diagnostics are read through this one.
    """
    empty = (np.array([], dtype=int), np.array([], dtype=float))
    path = os.path.join(metrics_dir, SERIES_STORE)
    if not os.path.isdir(path):
        return empty
    try:
        with xr.open_zarr(path) as ds:
            da = ds["value"].sel(diagnostic=diagnostic)
            years = np.asarray(ds["year"].values, dtype=int)
            values = np.asarray(da.values, dtype=float)
    except (KeyError, ValueError, OSError):
        return empty
    order = np.argsort(years)
    return years[order], values[order]


SPREADS = ("minmax", "std")


def member_spread(series, spread="minmax"):
    """Ensemble mean and spread band from several members' series.

    ``ml-eval signal`` collapses the ensemble when it computes a signal, so a
    per-member view needs one run per member (``ml-eval signal --member-num k``,
    each with its own ``--output``). Give this function those runs' series and it
    returns the line to draw and the band around it, aligned on the union of
    their year axes.

    Parameters
    ----------
    series : sequence of (years, values)
        One entry per member, as returned by :func:`read_series`.
    spread : {"minmax", "std"}
        ``"minmax"`` bands the full envelope of the members, ``"std"`` the mean
        +/- one standard deviation across them.

    Returns
    -------
    (years, mean, lo, hi)
        Empty arrays when nothing was readable. With a single member the band
        collapses onto the line.
    """
    if spread not in SPREADS:
        raise ValueError(f"spread must be one of {SPREADS}, got {spread!r}.")
    series = [(y, v) for y, v in series if y.size]
    if not series:
        empty = np.array([], dtype=int)
        return empty, empty.astype(float), empty.astype(float), empty.astype(float)

    years = np.unique(np.concatenate([y for y, _ in series]))
    stack = np.full((len(series), years.size), np.nan)
    for i, (y, v) in enumerate(series):
        stack[i, np.searchsorted(years, y)] = v

    with np.errstate(invalid="ignore"):
        mean = np.nanmean(stack, axis=0)
        if spread == "minmax":
            lo, hi = np.nanmin(stack, axis=0), np.nanmax(stack, axis=0)
        else:
            sd = np.nanstd(stack, axis=0)
            lo, hi = mean - sd, mean + sd
    return years, mean, lo, hi


def read_series_spread(metrics_dir, index, spread="minmax"):
    """The stored ensemble spread of one index, or empty when there is none.

    ``ml-eval signal`` records ``<index>_series_{min,max,std}`` alongside the
    mean series whenever the source had more than one member and no single
    member was selected -- so a spread band costs no extra runs and no extra
    stores. Returns ``(years, lo, hi)``, empty when the run was single-member
    (or predates that output).

    Parameters
    ----------
    metrics_dir : str
        Directory holding ``metrics_signal_series.zarr``.
    index : str
        Index key, as in :func:`read_series`.
    spread : {"minmax", "std"}
        ``"minmax"`` reads the stored envelope; ``"std"`` builds the band as the
        mean +/- one stored standard deviation.
    """
    if spread not in SPREADS:
        raise ValueError(f"spread must be one of {SPREADS}, got {spread!r}.")
    empty = (
        np.array([], dtype=int),
        np.array([], dtype=float),
        np.array([], dtype=float),
    )

    if spread == "minmax":
        ylo, lo = read_diagnostic(metrics_dir, f"{index}_series_min")
        yhi, hi = read_diagnostic(metrics_dir, f"{index}_series_max")
        if not ylo.size or not np.array_equal(ylo, yhi):
            return empty
        return ylo, lo, hi

    ym, mean = read_diagnostic(metrics_dir, f"{index}_series")
    ys, sd = read_diagnostic(metrics_dir, f"{index}_series_std")
    if not ys.size or not np.array_equal(ym, ys):
        return empty
    return ym, mean - sd, mean + sd


def _merge_series(primary, extra):
    """Union of two ``(years, values)`` series on one year axis; primary wins.

    Used to graft a baseline-period run onto the run being plotted, so the
    baseline years are both subtracted and drawn.
    """
    py, pv = primary
    ey, ev = extra
    keep = ~np.isin(ey, py)
    years = np.concatenate([py, ey[keep]])
    values = np.concatenate([pv, ev[keep]])
    order = np.argsort(years)
    return years[order], values[order]


def _baseline_mean(years, values, baseline) -> float:
    """Mean of ``values`` over the closed year window ``baseline``."""
    y0, y1 = baseline
    sel = (years >= y0) & (years <= y1) & np.isfinite(values)
    return float(np.mean(values[sel])) if sel.any() else np.nan


def _select_years(years, values, window):
    """Restrict to a closed ``(y0, y1)`` window or an explicit set of years.

    A *tuple* is always the closed window; any other iterable (list, range,
    array) is always the explicit set -- so ``[1981, 2060]`` means those two
    years, not everything between them.
    """
    if window is None:
        return years, values
    if isinstance(window, tuple):
        if len(window) != 2:
            raise ValueError(
                f"a tuple year window must be (y0, y1); got {window!r}. Pass a "
                "list for an explicit set of years."
            )
        sel = (years >= window[0]) & (years <= window[1])
    else:
        sel = np.isin(years, np.asarray(list(window), dtype=int))
    return years[sel], values[sel]


def _break_gaps(years: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Insert NaNs where the year axis jumps, so the line breaks at the gap.

    A signal run holds two disjoint periods on one axis (e.g. 1981-2000 and
    2041-2060); without this the plot would draw a straight line across the
    forty-year hole.
    """
    if years.size == 0:
        return years.astype(float), values
    out_y: list[float] = [float(years[0])]
    out_v: list[float] = [float(values[0])]
    for y, v in zip(years[1:], values[1:]):
        if y - out_y[-1] > 1:
            out_y.append(float(out_y[-1]) + 0.5)
            out_v.append(np.nan)
        out_y.append(float(y))
        out_v.append(float(v))
    return np.asarray(out_y), np.asarray(out_v)


def _order_series_models(
    per_source: Mapping[str, tuple[np.ndarray, np.ndarray]],
    models: Sequence[str] | None,
    reference: str | None,
    driver: str | None,
) -> list[str]:
    """
    Filter non-empty series and place ``reference`` and ``driver`` first.

    Parameters
    ----------
    per_source : Mapping[str, tuple[np.ndarray, np.ndarray]]
        Mapping of source labels to ``(years, values)`` arrays.
    models : Sequence[str] | None
        Optional explicit subset/order of labels.
    reference : str | None
        Optional reference label to place first.
    driver : str | None
        Optional driver label to place second.

    Returns
    -------
    list[str]
        Ordered non-empty source labels.
    """
    ordered = (
        list(per_source) if models is None else [m for m in models if m in per_source]
    )
    for special in (driver, reference):
        if special is not None and special in ordered:
            ordered = [special] + [m for m in ordered if m != special]
    return [m for m in ordered if per_source[m][0].size]


def _assign_series_colors(
    models: list[str],
    reference: str | None,
    driver: str | None,
    variant_of: dict[str, str],
    colors: Sequence[Any],
) -> dict[str, Any]:
    """
    Assign categorical line colors to base models and copy them to variants.

    Parameters
    ----------
    models : list[str]
        Ordered plotted source labels.
    reference : str | None
        Reference source label (styled in ink, not categorical palette).
    driver : str | None
        Driver source label (styled in ink, not categorical palette).
    variant_of : dict[str, str]
        Mapping from variant labels to their base labels.
    colors : Sequence[Any]
        Categorical color palette.

    Returns
    -------
    dict[str, Any]
        Mapping of non-special model labels to assigned matplotlib colors.
    """
    n_colored = sum(
        1 for m in models if m not in (reference, driver) and m not in variant_of
    )
    if n_colored > len(colors):
        raise ValueError(
            f"{n_colored} colour-carrying sources exceed the {len(colors)} "
            "categorical colours; "
            "plot fewer models, pair them with variant_of=, or pass a longer "
            "colors= sequence."
        )
    color_of: dict[str, Any] = {}
    slot = 0
    for label in models:
        if label in (reference, driver) or label in variant_of:
            continue
        color_of[label] = colors[slot % len(colors)]
        slot += 1
    for label in models:
        base = variant_of.get(label)
        if base is None:
            continue
        if base in color_of:
            color_of[label] = color_of[base]
        else:
            color_of[label] = colors[slot % len(colors)]
            slot += 1
    return color_of


def _resolve_line_style(
    label: str,
    reference: str | None,
    driver: str | None,
    variant_of: dict[str, str],
    color_of: dict[str, Any],
) -> dict[str, Any]:
    """
    Build the matplotlib plot style dictionary for one series label.

    Parameters
    ----------
    label : str
        Source label being drawn.
    reference : str | None
        Reference source label.
    driver : str | None
        Driver source label.
    variant_of : dict[str, str]
        Mapping of variant labels to base labels.
    color_of : dict[str, Any]
        Assigned categorical colors for model labels.

    Returns
    -------
    dict[str, Any]
        Keyword arguments forwarded to ``ax.plot``.
    """
    if label == reference:
        return dict(REFERENCE_STYLE)
    if label == driver:
        return dict(DRIVER_STYLE)
    style: dict[str, Any] = dict(MODEL_STYLE, color=color_of[label])
    if label in variant_of:
        style.update(VARIANT_STYLE)
    return style


def _draw_series_lines(
    ax: Any,
    models: list[str],
    per_source: Mapping[str, tuple[np.ndarray, np.ndarray]],
    bands: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None,
    years: Any,
    reference: str | None,
    driver: str | None,
    variant_of: dict[str, str],
    color_of: dict[str, Any],
) -> None:
    """
    Draw time-series lines and optional shaded spread bands onto ``ax``.

    Parameters
    ----------
    ax : Any
        Matplotlib Axes object.
    models : list[str]
        Ordered source labels to plot.
    per_source : Mapping[str, tuple[np.ndarray, np.ndarray]]
        Mapping of labels to ``(years, values)`` series.
    bands : Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None
        Optional mapping of labels to ``(years, lo, hi)`` spread bands.
    years : Any
        Optional year window or explicit year subset.
    reference : str | None
        Reference source label.
    driver : str | None
        Driver source label.
    variant_of : dict[str, str]
        Mapping of variant labels to base labels.
    color_of : dict[str, Any]
        Assigned categorical colors for model labels.

    Returns
    -------
    None
    """
    for label in models:
        y, v = _select_years(*per_source[label], years)
        if not y.size:
            continue
        style = _resolve_line_style(label, reference, driver, variant_of, color_of)
        py, pv = _break_gaps(y, v)
        band = (bands or {}).get(label)
        if band is not None:
            by, blo = _break_gaps(*_select_years(band[0], band[1], years))
            _, bhi = _break_gaps(*_select_years(band[0], band[2], years))
            ax.fill_between(
                by,
                blo,
                bhi,
                color=style.get("color", "0.4"),
                alpha=0.20,
                lw=0,
                zorder=1,
            )
        ax.plot(py, pv, label=label, **style)


def _style_series_axes(
    ax: Any,
    var: str,
    index: str,
    units: str | None,
    is_anomaly: bool,
    baseline: tuple[int, int] | None,
    season: str,
    title: str | None,
    n_models: int,
    legend_ncol: int | None,
) -> None:
    """
    Apply labels, grid, spines, title, and legend formatting to a series axis.

    Parameters
    ----------
    ax : Any
        Matplotlib Axes object.
    var : str
        Variable name.
    index : str
        Index key.
    units : str | None
        Optional unit label for the y-axis.
    is_anomaly : bool
        Whether the plotted values are anomalies.
    baseline : tuple[int, int] | None
        Optional baseline year range quoted in the default title.
    season : str
        Season label used in the default title.
    title : str | None
        Optional custom title override.
    n_models : int
        Total number of plotted lines.
    legend_ncol : int | None
        Optional explicit legend column count.

    Returns
    -------
    None
    """
    if is_anomaly:
        ax.axhline(0.0, color="0.6", lw=0.8, zorder=1)
    name = INDEX_LABEL.get(index, index)
    unit_txt = f"  [{units}]" if units else ""
    ax.set_ylabel(
        f"{var} {name} anomaly{unit_txt}" if is_anomaly else f"{var} {name}{unit_txt}"
    )
    ax.set_xlabel("year")
    ax.grid(color="0.9", lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("0.6")
    ax.tick_params(colors="0.3", length=3)

    if title is None:
        head = (
            f"Climate-change signal — {var} {name} anomaly from the "
            f"{baseline[0]}-{baseline[1]} mean"
            if is_anomaly and baseline
            else f"{var} — {name} — {season}"
        )
    else:
        head = title
    ax.set_title(head, fontsize=12, pad=10)

    if n_models > 1:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=legend_ncol or min(n_models, 5),
            frameon=False,
            fontsize=9,
        )


def render_series(
    per_source: Mapping[str, tuple[np.ndarray, np.ndarray]],
    var: str,
    index: str,
    out_dir: str,
    *,
    models: Sequence[str] | None = None,
    bands: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    variant_of: Mapping[str, str] | None = None,
    reference: str | None = None,
    driver: str | None = None,
    years: tuple[int, int] | Iterable[int] | None = None,
    season: str = "annual",
    **kwargs: Any,
) -> str | None:
    """
    Render the interannual time-series panel from precomputed series.

    Parameters
    ----------
    per_source : Mapping[str, tuple[np.ndarray, np.ndarray]]
        ``{label: (years, values)}`` mapping already in target units.
    var : str
        Variable name.
    index : str
        Index key.
    out_dir : str
        Directory for the PNG (created if needed).
    models : Sequence[str] | None, optional
        Subset/order of the lines (default: every key of ``per_source``).
    bands : Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None, optional
        ``{label: (years, lo, hi)}`` shaded ensemble spread bands.
    variant_of : Mapping[str, str] | None, optional
        ``{variant_label: base_label}`` mapping reusing base colours with dashed lines.
    reference : str | None, optional
        Label drawn as the truth line (thick black) and listed first in the legend.
    driver : str | None, optional
        Label drawn as the driving line (dashed grey).
    years : tuple[int, int] | Iterable[int] | None, optional
        Closed ``(y0, y1)`` window or explicit years to display.
    season : str, default "annual"
        Label only -- title and output file name.
    **kwargs : Any
        Optional formatting keywords: ``units``, ``is_anomaly``, ``baseline``,
        ``title``, ``filename``, ``colors``, ``figsize``, ``legend_ncol``.

    Returns
    -------
    str | None
        Path of the written PNG, or ``None`` if there was nothing to plot.
    """
    units: str | None = kwargs.pop("units", None)
    is_anomaly: bool = bool(kwargs.pop("is_anomaly", False))
    baseline: tuple[int, int] | None = kwargs.pop("baseline", None)
    title: str | None = kwargs.pop("title", None)
    filename: str | None = kwargs.pop("filename", None)
    colors: Sequence[Any] = kwargs.pop("colors", SERIES_COLORS)
    figsize: tuple[float, float] | None = kwargs.pop("figsize", None)
    legend_ncol: int | None = kwargs.pop("legend_ncol", None)
    if kwargs:
        raise TypeError(
            f"render_series() got unexpected keyword arguments: {sorted(kwargs)}"
        )

    ordered_models = _order_series_models(per_source, models, reference, driver)
    if not ordered_models:
        return None
    variant_map = dict(variant_of or {})
    color_of = _assign_series_colors(
        ordered_models, reference, driver, variant_map, colors
    )

    fig, ax = plt.subplots(figsize=figsize or (9.0, 4.6))
    _draw_series_lines(
        ax,
        ordered_models,
        per_source,
        bands,
        years,
        reference,
        driver,
        variant_map,
        color_of,
    )
    _style_series_axes(
        ax,
        var,
        index,
        units,
        is_anomaly,
        baseline,
        season,
        title,
        len(ordered_models),
        legend_ncol,
    )

    os.makedirs(out_dir, exist_ok=True)
    suffix = "_anom" if is_anomaly else ""
    path = os.path.join(
        out_dir, filename or f"series_{var}_{index}{suffix}_{season}.png"
    )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[series] {path}  (lines: {', '.join(ordered_models)})")
    return path


def _normalize_series_paths(
    paths: Mapping[str, Any] | Sequence[str],
) -> dict[str, Any]:
    """
    Normalise source path specs while preserving multi-member path sequences.

    Parameters
    ----------
    paths : Mapping[str, Any] | Sequence[str]
        Mapping of labels to single paths or member path lists, or a sequence of paths.

    Returns
    -------
    dict[str, Any]
        Ordered mapping from label to normalised path string or list of path strings.
    """
    members: dict[str, list[str]] = {}
    if isinstance(paths, dict):
        flat: dict[str, Any] = {}
        for label, spec in paths.items():
            if isinstance(spec, (list, tuple, set)):
                members[str(label)] = [str(p) for p in spec]
                flat[label] = next(iter(spec))
            else:
                flat[label] = spec
        by_label: dict[str, Any] = dict(normalize_paths(flat))
        by_label.update(members)
        return by_label
    return dict(normalize_paths(paths))


def _apply_special_series_paths(
    by_label: dict[str, Any],
    reference: str | None,
    reference_path: str | None,
    driver: str | None,
    driver_path: str | None,
) -> None:
    """
    Validate and merge optional ``reference_path`` and ``driver_path`` overrides.

    Parameters
    ----------
    by_label : dict[str, Any]
        Normalised source mapping updated in place.
    reference : str | None
        Reference source label.
    reference_path : str | None
        Optional explicit directory override for ``reference``.
    driver : str | None
        Driver source label.
    driver_path : str | None
        Optional explicit directory override for ``driver``.

    Returns
    -------
    None
    """
    for name, label, override in (
        ("reference", reference, reference_path),
        ("driver", driver, driver_path),
    ):
        if override is not None:
            if label is None:
                raise ValueError(f"{name}_path= given without {name}=.")
            by_label[label] = override
        elif label is not None and label not in by_label:
            raise KeyError(
                f"{name} '{label}' is neither a label of paths "
                f"({', '.join(by_label)}) nor given via {name}_path=."
            )


def _read_one_series(base: str, var: str, index: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Read one run's annual series for ``(var, index)``, returning empty arrays if missing.

    Parameters
    ----------
    base : str
        Base directory for one run.
    var : str
        Variable name.
    index : str
        Index key.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(years, values)`` arrays.
    """
    d = metrics_dir(base, var)
    if not os.path.isdir(d):
        return np.array([], dtype=int), np.array([], dtype=float)
    return read_series(d, index)


def _read_raw_source_and_band(
    base: Any,
    var: str,
    index: str,
    spread: str | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    str,
]:
    """
    Read raw annual series and optional spread band for one source spec.

    Parameters
    ----------
    base : Any
        Single base path string or sequence of member base paths.
    var : str
        Variable name.
    index : str
        Index key.
    spread : str | None
        Optional spread mode (``"minmax"`` or ``"std"``).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray] | None, str]
        Years array, values array, optional ``(years, lo, hi)`` band, and a
        path description for logging.
    """
    band: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if isinstance(base, (list, tuple, set)):
        member_series = [_read_one_series(b, var, index) for b in base]
        years_v, values, lo, hi = member_spread(member_series, spread or "minmax")
        if spread is not None and years_v.size:
            band = (years_v, lo, hi)
        return years_v, values, band, ", ".join(str(b) for b in base)

    desc = metrics_dir(base, var)
    years_v, values = _read_one_series(base, var, index)
    if spread is not None and os.path.isdir(desc):
        by, blo, bhi = read_series_spread(desc, index, spread)
        if by.size:
            band = (by, blo, bhi)
    return years_v, values, band, desc


def _apply_scale_and_baseline(
    label: str,
    years_v: np.ndarray,
    values: np.ndarray,
    band: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    scale: float,
    baseline: tuple[int, int] | None,
) -> tuple[
    tuple[np.ndarray, np.ndarray] | None,
    tuple[np.ndarray, np.ndarray, np.ndarray] | None,
]:
    """
    Scale series/band values and optionally subtract the baseline-window mean.

    Parameters
    ----------
    label : str
        Source label for warning messages.
    years_v : np.ndarray
        Year coordinates.
    values : np.ndarray
        Raw annual values.
    band : tuple[np.ndarray, np.ndarray, np.ndarray] | None
        Optional ensemble spread band.
    scale : float
        Multiplicative unit conversion factor.
    baseline : tuple[int, int] | None
        Optional ``(y0, y1)`` baseline year window.

    Returns
    -------
    tuple[tuple[np.ndarray, np.ndarray] | None, tuple[np.ndarray, np.ndarray, np.ndarray] | None]
        Transformed ``(years, values)`` pair (or ``None`` if baseline has no data)
        and transformed band.
    """
    scaled_values = values * scale
    scaled_band = (
        (band[0], band[1] * scale, band[2] * scale) if band is not None else None
    )
    if baseline is None:
        return (years_v, scaled_values), scaled_band

    base_mean = _baseline_mean(years_v, scaled_values, baseline)
    if not np.isfinite(base_mean):
        print(
            f"[series] skip {label}: no data in the baseline window "
            f"{baseline[0]}-{baseline[1]}"
        )
        return None, None

    shifted_values = scaled_values - base_mean
    shifted_band = (
        (scaled_band[0], scaled_band[1] - base_mean, scaled_band[2] - base_mean)
        if scaled_band is not None
        else None
    )
    return (years_v, shifted_values), shifted_band


def _load_source_series_and_band(
    label: str,
    base: Any,
    var: str,
    index: str,
    spread: str | None,
    baseline: tuple[int, int] | None,
    base_by_label: dict[str, str],
    scale: float,
) -> tuple[
    tuple[np.ndarray, np.ndarray] | None,
    tuple[np.ndarray, np.ndarray, np.ndarray] | None,
]:
    """
    Load, scale, merge baseline, and anomalise one source's series and spread band.

    Parameters
    ----------
    label : str
        Source label.
    base : Any
        Single base path string or sequence of member base paths.
    var : str
        Variable name.
    index : str
        Index key.
    spread : str | None
        Optional spread mode (``"minmax"`` or ``"std"``).
    baseline : tuple[int, int] | None
        Optional ``(y0, y1)`` baseline year window for anomaly calculation.
    base_by_label : dict[str, str]
        Optional separate baseline run paths keyed by label.
    scale : float
        Multiplicative unit conversion factor.

    Returns
    -------
    tuple[tuple[np.ndarray, np.ndarray] | None, tuple[np.ndarray, np.ndarray, np.ndarray] | None]
        Processed ``(years, values)`` series (or ``None`` if skipped) and optional
        ``(years, lo, hi)`` band.
    """
    years_v, values, band, desc = _read_raw_source_and_band(base, var, index, spread)
    if baseline is not None and label in base_by_label:
        bd = metrics_dir(base_by_label[label], var)
        if os.path.isdir(bd):
            years_v, values = _merge_series((years_v, values), read_series(bd, index))

    if not years_v.size:
        print(f"[series] skip {label}: no {index} series under {desc}")
        return None, None

    return _apply_scale_and_baseline(label, years_v, values, band, scale, baseline)


def plot_var_series(
    paths: Mapping[str, Any] | Sequence[str],
    out: str,
    var: str,
    index: str | None = None,
    *,
    reference: str | None = None,
    driver: str | None = None,
    baseline: tuple[int, int] | None = None,
    years: tuple[int, int] | Iterable[int] | None = None,
    scale: float = 1.0,
    spread: str | None = None,
    season: str = "annual",
    **kwargs: Any,
) -> str | None:
    """
    Plot one interannual panel for one variable and one index.

    Convenience wrapper over :func:`read_series` + :func:`render_series`.

    Parameters
    ----------
    paths : Mapping[str, Any] | Sequence[str]
        ``{label: path}`` mapping (or sequence of paths); values may also be a
        sequence of per-member paths.
    out : str
        Output directory for the PNG.
    var : str
        Variable to plot (one panel).
    index : str | None, optional
        Index key to plot; defaults to the variable's first stored index.
    reference : str | None, optional
        Label of the truth line (thick black).
    driver : str | None, optional
        Label of the driving line (dashed grey).
    baseline : tuple[int, int] | None, optional
        ``(y0, y1)`` closed year window for anomaly calculation.
    years : tuple[int, int] | Iterable[int] | None, optional
        Closed ``(y0, y1)`` window or explicit years to display.
    scale : float, default 1.0
        Multiplicative unit conversion applied before anomaly removal.
    spread : str | None, optional
        Ensemble spread mode (``"minmax"`` or ``"std"``).
    season : str, default "annual"
        Label only -- title and output file name.
    **kwargs : Any
        Optional keywords: ``reference_path``, ``driver_path``,
        ``baseline_paths``, ``units``, plus arguments forwarded to
        :func:`render_series` (``title``, ``filename``, ``colors``, ``figsize``,
        ``legend_ncol``, ``variant_of``).

    Returns
    -------
    str | None
        Path of the PNG written, or ``None`` if no source had data.
    """
    reference_path: str | None = kwargs.pop("reference_path", None)
    driver_path: str | None = kwargs.pop("driver_path", None)
    baseline_paths: Mapping[str, str] | Sequence[str] | None = kwargs.pop(
        "baseline_paths", None
    )
    units: str | None = kwargs.pop("units", None)

    by_label = _normalize_series_paths(paths)
    resolved_index = _check_index(var, index)
    _apply_special_series_paths(
        by_label, reference, reference_path, driver, driver_path
    )

    base_by_label = normalize_paths(baseline_paths) if baseline_paths else {}
    if base_by_label and baseline is None:
        print("[series] baseline_paths given without baseline= — ignored.")

    per_source: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    bands: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for label, base in by_label.items():
        series_pair, band = _load_source_series_and_band(
            label, base, var, resolved_index, spread, baseline, base_by_label, scale
        )
        if series_pair is not None:
            per_source[label] = series_pair
            if band is not None:
                bands[label] = band

    path = render_series(
        per_source,
        var,
        resolved_index,
        out,
        models=[m for m in by_label if m in per_source],
        bands=bands or None,
        reference=reference,
        driver=driver,
        years=years,
        units=units,
        is_anomaly=baseline is not None,
        baseline=baseline,
        season=season,
        **kwargs,
    )
    if path is None:
        print(f"[series] {var}/{resolved_index}: no source had a series — skipping.")
    return path
