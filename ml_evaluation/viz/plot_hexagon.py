# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

"""
Evaluation *hexagon* radar plots for ML RCM emulators.

Renders the 6-metric performance hexagon per variable from the zarr bundles a
reference ``ml-eval fast`` call writes (metrics_fast_field / metrics_fast_float /
metrics_fast_pr_field). Each store holds one ``value`` array stacked along a
``diagnostic`` dimension, selected with ``ds["value"].sel(diagnostic=<name>)``.

The hexagon axes differ by variable:
    non-precip : RMSE, bias mean, bias P01, bias P99, bias lag-1 corr, RALSD
    precip (pr): RMSE, bias R01, bias Rx1day, bias SDII, bias lag-1 corr, RALSD

Every metric is an *error* (lower is better); bias fields are reduced to a domain
scalar as mean(|field|), RMSE/RALSD are already scalars. Two radial-normalisation
modes:

  * default          -- each axis min-max normalised across the plotted models,
                        0 = best-in-set (centre), 1 = worst-in-set (rim).
  * reference=MODEL  -- each axis is the % improvement over the reference,
                        100 * (err(MODEL) - err) / err(MODEL); the reference is
                        the zero hexagon (dashed), outward = better.

Locating the data
-----------------
Every entry point takes an explicit ``paths`` spec -- ``{label: path}``, where
``label`` is the name shown in the figure and ``path`` is that model's base
directory. One variable's stores are read from ``<path>/<var>/``. Nothing is
searched, and no directory convention is assumed; see :func:`normalize_paths`
for the accepted spellings. ``season`` is a label for the title and the file
name only.

Public API
----------
normalize_paths(paths)
    Normalise a model->directory spec into an ordered ``{label: path}`` dict.
metrics_dir(path, var)
    The directory holding one variable's stores: ``<path>/<var>``.
read_hexagon_metrics(metrics_dir, var, *, member_dim, member_num)
    The hexagon-axis scalars for one ``ml-eval fast --output`` directory. Depends
    only on ml-eval's output format -- layout-agnostic, reusable by any project.
select_member(da, member_dim, member_num)
    Pick one realisation (or the mean over them) from a stored metric. Shared by
    every reader in this package.
plot_hexagon(per_model, var, out_dir, *, models=None, reference=None, season)
    Render one variable's hexagon from precomputed {label: {metric: value}}.
plot_hexagons(paths, out, variables, *, reference, season)
    Plot one hexagon per variable, one series per entry of ``paths``.
daily_sigma(metrics_dir, *, member_dim, member_num)
    Observed daily standard deviation of the truth -- the denominator the
    scorecard uses to keep physically negligible differences pale.
variability_scale(metrics_dir, metric_key, *, member_dim, member_num)
    That sigma for the metrics carrying the variable's units, NaN for the ones
    that carry none.
plot_multivar_skill_scorecard(paths, out, variables, *, reference, season, ...)
    Model x variable grid of six-wedge hexagons, coloured by how much lower each
    model's error is than ``reference``'s, as a % of the observed daily
    variability (``scale="relative"`` for the older % change in error).

Example
-------
    from ml_evaluation.viz.plot_hexagon import plot_hexagons
    plot_hexagons(
        {
            "UNET-MULTI":  "/.../MULTIV-RCM_EC-Earth3_2041-2060/annual",
            "UNET-SINGLE": "/.../SINGV-RCM_EC-Earth3_2041-2060/annual",
            "RESDIFF_V3":  "/.../RESDIFF-RCM_EC-Earth3_2041-2060/annual",
        },
        "/.../FIGURES/hexagon/figures",
        ["pr", "tasmax"],
        reference="UNET-MULTI",
    )
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import os
from typing import Any

import numpy as np
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = 1e-12
_FAST_FLOAT_STORE = "metrics_fast_float.zarr"
_FAST_FIELD_STORE = "metrics_fast_field.zarr"
_FAST_PR_FIELD_STORE = "metrics_fast_pr_field.zarr"
_LABEL_BIAS_LAG1 = "Bias lag-1 corr"

# metric key -> (zarr store, diagnostic name, use_abs). All are errors (low=best).
METRIC_SRC = {
    "rmse": (_FAST_FLOAT_STORE, "rmse_float", False),
    "ralsd": (_FAST_FLOAT_STORE, "ralsd_float", False),
    "bias_acorr": (_FAST_FIELD_STORE, "bias_acorr_field", True),
    "bias_mean": (_FAST_FIELD_STORE, "bias_mean_field", True),
    "bias_p01": (_FAST_FIELD_STORE, "bias_p1_field", True),
    "bias_p99": (_FAST_FIELD_STORE, "bias_p99_field", True),
    "bias_rx1day": (_FAST_FIELD_STORE, "bias_max1day_field", True),
    "bias_r01": (_FAST_PR_FIELD_STORE, "bias_r1_field", True),
    "bias_sdii": (_FAST_PR_FIELD_STORE, "bias_sdii_field", True),
}

# Denominator of the scorecard wedges in the default ``scale="variability"``
# mode: the *observed* variability of the truth, taken from the reference run's
# ``targ_*`` fields and identical for every model, so a wedge answers "how big is
# this error difference compared with how much the observed quantity itself
# varies?" instead of "how big is it compared with the reference model's own
# error?" -- a question whose answer cannot tell a 0.10 K vs 0.23 K P01 bias
# (both negligible) from a 2.3 K vs 5.0 K one.
#
# Every metric carrying the variable's own units is divided by the SAME number,
# the observed daily standard deviation (see :func:`daily_sigma`). One scale per
# variable keeps the wedges of a cell comparable with each other.
SCALE_IS_SIGMA = {
    "rmse",
    "bias_mean",
    "bias_p01",
    "bias_p99",
    "bias_rx1day",
    "bias_sdii",
}

# The remaining metrics have no sigma-compatible scale -- lag-1 correlation is
# dimensionless, wet-day frequency is a day count, RALSD is a ratio of spectra
# spanning orders of magnitude between variables. They keep the reference model's
# own error as denominator, i.e. the relative formula, remapped by the caller so
# that a +/-100% relative change fills the bar.
SCALE_IS_REFERENCE = {"bias_acorr", "bias_r01", "ralsd"}

# Default colour saturation per scale mode. In "variability" units the useful
# range is a fraction of the observed spread, so +/-100% would wash the plate out.
DEFAULT_CLIP = {"variability": 25.0, "relative": 100.0}

# hexagon axes (metric key, axis label) per variable type
HEX_TEMP = [
    ("rmse", "RMSE"),
    ("bias_mean", "Bias mean"),
    ("bias_p01", "Bias P01"),
    ("bias_p99", "Bias P99"),
    ("bias_acorr", _LABEL_BIAS_LAG1),
    ("ralsd", "RALSD"),
]
HEX_PR = [
    ("rmse", "RMSE"),
    ("bias_r01", "Bias R01"),
    ("bias_rx1day", "Bias Rx1day"),
    ("bias_sdii", "Bias SDII"),
    ("bias_acorr", _LABEL_BIAS_LAG1),
    ("ralsd", "RALSD"),
]


def hexagon_axes(var):
    """The (metric_key, axis_label) list for `var` (pr uses precip-specific axes)."""
    return HEX_PR if var == "pr" else HEX_TEMP


# Scorecard wedge order, indexed 0..5 as drawn by ``_wedge``:
#   0 top, 1 upper-left, 2 lower-left, 3 bottom, 4 lower-right, 5 upper-right.
# Upper 3 (top, upper-left, upper-right): RMSE, Bias lag-1 corr, RALSD.
# Lower 3 (lower-left, bottom, lower-right): Bias P01, Bias mean, Bias P99
# (Bias R01, Bias SDII, Bias Rx1day for pr). Columns pair upper/lower:
# RMSE↕P01, lag-1 corr↕mean, RALSD↕P99.
SCORECARD_TEMP = [
    ("bias_acorr", _LABEL_BIAS_LAG1),  # 0 top
    ("rmse", "RMSE"),  # 1 upper-left
    ("bias_p01", "Bias P01"),  # 2 lower-left
    ("bias_mean", "Bias mean"),  # 3 bottom
    ("bias_p99", "Bias P99"),  # 4 lower-right
    ("ralsd", "RALSD"),  # 5 upper-right
]
SCORECARD_PR = [
    ("bias_acorr", _LABEL_BIAS_LAG1),  # 0 top
    ("rmse", "RMSE"),  # 1 upper-left
    ("bias_r01", "Bias R01"),  # 2 lower-left
    ("bias_sdii", "Bias SDII"),  # 3 bottom
    ("bias_rx1day", "Bias Rx1day"),  # 4 lower-right
    ("ralsd", "RALSD"),  # 5 upper-right
]


def scorecard_axes(var):
    """The (metric_key, wedge_label) list for `var` in the scorecard hexagon."""
    return SCORECARD_PR if var == "pr" else SCORECARD_TEMP


def select_member(da, member_dim="member", member_num=0):
    """Reduce the ensemble dimension of a stored metric to one field.

    ml-eval scores every realisation separately, so a generative model's metrics
    carry a ``member`` dimension (length 1 for a deterministic one). Averaging it
    away is *not* the same quantity as the metric of one member, so every reader
    in ``ml_evaluation.viz`` selects explicitly instead of collapsing silently.

    Parameters
    ----------
    da : xr.DataArray
        A stored diagnostic, possibly carrying ``member_dim``.
    member_dim : str or None
        Name of the ensemble dimension. None (or a dimension the data does not
        have) leaves ``da`` untouched.
    member_num : int
        ``>= 0`` selects that member; ``< 0`` averages over the members (the
        mean *of the metric*, which is still not the metric of the ensemble
        mean field -- for that, score the ensemble mean with
        ``ml-eval ... --member-num -1``).

    Returns
    -------
    xr.DataArray
        ``da`` reduced along ``member_dim``, or unchanged.
    """
    if member_dim is None or member_dim not in getattr(da, "dims", ()):
        return da
    if member_num < 0:
        return da.mean(dim=member_dim)
    if member_num in np.asarray(da[member_dim].values):
        return da.sel({member_dim: member_num}, drop=True)
    print(f"Warning: member_num {member_num} doesn't exist so use first member.")
    return da.isel({member_dim: 0}, drop=True)


def _read_metric(
    metrics_dir: str, metric_key: str, *, member_dim="member", member_num=0
) -> float:
    """Domain scalar for one metric: select the diagnostic from its zarr bundle,
    pick the member, and reduce over any remaining dims (mean of |field| for
    biases)."""
    store, diag, use_abs = METRIC_SRC[metric_key]
    path = os.path.join(metrics_dir, store)
    if not os.path.isdir(path):
        return np.nan
    try:
        with xr.open_zarr(path) as ds:
            da = select_member(ds["value"].sel(diagnostic=diag), member_dim, member_num)
    except (KeyError, OSError):
        return np.nan
    if use_abs:
        da = np.abs(da)
    # mean over lat/lon (fields) or no-op (floats)
    return float(da.mean(dtype="float64").values)


def daily_sigma(metrics_dir: str, *, member_dim="member", member_num=0) -> float:
    """Observed daily variability of the variable, in its own units.

    The domain mean of the truth's local temporal standard deviation,
    ``targ_std_field``, which ``ml-eval fast`` writes into
    ``metrics_fast_field.zarr``. It is the denominator every unit-carrying
    scorecard wedge is divided by.

    Returns
    -------
    float
        The scale, or NaN when the store predates ``targ_std_field`` -- there is
        deliberately no approximation from other stored diagnostics, so a stale
        store shows as a blank wedge rather than as a plausible wrong colour.
    """
    std = _read_target(
        metrics_dir,
        _FAST_FIELD_STORE,
        "targ_std_field",
        member_dim=member_dim,
        member_num=member_num,
    )
    return np.nan if std is None else float(std.mean(dtype="float64").values)


def _read_target(
    metrics_dir: str, store: str, diag: str, *, member_dim="member", member_num=0
):
    """The stored truth field ``diag`` of ``store``, or None if unavailable."""
    path = os.path.join(metrics_dir, store)
    if not os.path.isdir(path):
        return None
    try:
        with xr.open_zarr(path) as ds:
            return select_member(
                ds["value"].sel(diagnostic=diag), member_dim, member_num
            ).load()
    except (KeyError, OSError):
        return None


def variability_scale(
    metrics_dir: str, metric_key: str, *, member_dim="member", member_num=0
) -> float:
    """Observed variability to divide ``metric_key`` by, in the metric's units.

    Read from the truth fields of one run -- the reference model's, so every row
    of a scorecard is divided by the same number.

    * a metric in the variable's own units (RMSE and the biases of the mean, of a
      percentile, of Rx1day, of SDII) -- the observed daily standard deviation,
      :func:`daily_sigma`.
    * anything else (``bias_acorr``, ``bias_r01``, ``ralsd``) -- NaN: no
      sigma-compatible scale exists, and the caller falls back to the reference
      model's own error.

    Returns
    -------
    float
        The scale, or NaN when it is unavailable or degenerate.
    """
    if metric_key not in SCALE_IS_SIGMA:
        return np.nan
    scale = daily_sigma(metrics_dir, member_dim=member_dim, member_num=member_num)
    return scale if np.isfinite(scale) and scale > EPS else np.nan


def read_hexagon_metrics(
    metrics_dir: str, var: str, *, member_dim="member", member_num=0
) -> dict[str, float]:
    """Hexagon-axis scalars for `var` from one ``ml-eval fast --output`` dir.

    `metrics_dir` holds the metrics_fast_*.zarr stores written by a single
    ``ml-eval fast`` call. Returns ``{metric_key: scalar}`` for the axes of
    ``var``; a metric whose store/diagnostic is missing comes back as NaN.
    ``member_num`` picks the realisation to score (see :func:`select_member`).
    This depends only on ml-eval's output format -- no directory-layout
    assumptions."""
    return {
        k: _read_metric(metrics_dir, k, member_dim=member_dim, member_num=member_num)
        for k, _ in hexagon_axes(var)
    }


def _parse_path_entry(entry: Any) -> tuple[Any, Any]:
    """
    Extract a ``(label, path)`` pair from a single sequence entry.

    Parameters
    ----------
    entry : Any
        Either a ``{"label": ..., "path": ...}`` dict or a 2-element sequence.

    Returns
    -------
    tuple[Any, Any]
        Extracted ``(label, path)`` pair.
    """
    if isinstance(entry, dict):
        try:
            return entry["label"], entry["path"]
        except KeyError:
            raise ValueError(
                f"path entry {entry!r} needs both 'label' and 'path' keys."
            ) from None
    if isinstance(entry, (tuple, list)) and len(entry) == 2:
        return entry[0], entry[1]
    raise ValueError(
        f"cannot read path entry {entry!r}: expected a (label, path) "
        "pair or a {'label': ..., 'path': ...} dict."
    )


def normalize_paths(paths: Any) -> dict[str, str]:
    """
    Normalise a model-to-directory spec into an ordered ``{label: path}`` dict.

    Accepts a ``{label: path}`` mapping, a sequence of ``(label, path)`` pairs,
    or a sequence of ``{"label": ..., "path": ...}`` dictionaries.

    Parameters
    ----------
    paths : Any
        Non-empty model path specification.

    Returns
    -------
    dict[str, str]
        Ordered mapping of string labels to string directory paths.
    """
    if not paths:
        raise ValueError(
            "paths must be a non-empty {label: path} mapping "
            "(or a sequence of (label, path) / {'label','path'} entries)."
        )
    items = (
        list(paths.items())
        if isinstance(paths, dict)
        else [_parse_path_entry(entry) for entry in paths]
    )
    out: dict[str, str] = {}
    for label, path in items:
        if label in out:
            raise ValueError(f"duplicate label {label!r} in paths.")
        out[str(label)] = str(path)
    return out


def metrics_dir(path, var):
    """The directory holding one variable's zarr stores: ``<path>/<var>``."""
    return os.path.join(path, var)


def _normalise(values: np.ndarray) -> np.ndarray:
    """Error metrics -> [0,1] with 0 = best (min). NaNs pushed to the rim."""
    v = np.array(values, dtype=float)
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return np.ones_like(v)
    vmin, vmax = float(np.min(finite)), float(np.max(finite))
    norm = np.zeros_like(v) if vmax - vmin < EPS else (v - vmin) / (vmax - vmin)
    norm[~np.isfinite(v)] = 1.0
    return norm


def _pct_improvement(model_vals, ref_vals) -> np.ndarray:
    """Per-axis 100 * (score_ref - score_model) / score_ref.

    Score is an error, so positive = the model has a *lower* error than the
    reference (an improvement); 0 = same as the reference. Axes where the
    reference score is 0 or non-finite are returned as NaN (undefined)."""
    model = np.asarray(model_vals, dtype=float)
    ref = np.asarray(ref_vals, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = 100.0 * (ref - model) / ref
    pct[~np.isfinite(pct)] = np.nan
    return pct


def _resolve_hexagon_models(
    per_model: dict[str, dict[str, float]],
    models: Sequence[str] | None,
    reference: str | None,
) -> list[str]:
    """
    Resolve the ordered list of models to plot on a hexagon radar figure.

    Parameters
    ----------
    per_model : dict[str, dict[str, float]]
        Precomputed metric scalars per model.
    models : Sequence[str] | None
        Optional explicit model subset/order.
    reference : str | None
        Optional reference model label that must be included when provided.

    Returns
    -------
    list[str]
        Ordered list of available model labels.
    """
    resolved = (
        list(per_model) if models is None else [m for m in models if m in per_model]
    )
    if reference is not None:
        if reference not in per_model:
            raise KeyError(f"reference model '{reference}' not in per_model")
        if reference not in resolved:
            resolved = resolved + [reference]
    return resolved


def _compute_hexagon_radial_data(
    per_model: dict[str, dict[str, float]],
    models: list[str],
    keys: list[str],
    reference: str | None,
) -> tuple[dict[str, np.ndarray], float, float, list[float], list[str], str]:
    """
    Compute per-model radial values, y-limits, ticks, and subtitle for a hexagon.

    Parameters
    ----------
    per_model : dict[str, dict[str, float]]
        Precomputed metric scalars per model.
    models : list[str]
        Ordered models to plot.
    keys : list[str]
        Ordered hexagon metric keys.
    reference : str | None
        Optional baseline model label for ``% improvement`` mode.

    Returns
    -------
    tuple[dict[str, np.ndarray], float, float, list[float], list[str], str]
        Radial arrays by model, ``ymin``, ``ymax``, ``yticks``, ``ylabels``,
        and subtitle mode string.
    """
    if reference:
        ref_vals = [per_model[reference][k] for k in keys]
        vals_by_model = {
            m: _pct_improvement([per_model[m][k] for k in keys], ref_vals)
            for m in models
        }
        finite = np.concatenate(
            [v[np.isfinite(v)] for v in vals_by_model.values()] + [np.array([0.0])]
        )
        lo, hi = float(finite.min()), float(finite.max())
        pad = 0.10 * max(hi - lo, 1.0)
        ymin, ymax = min(0.0, lo) - pad, max(0.0, hi) + pad
        for v in vals_by_model.values():
            v[~np.isfinite(v)] = ymin
        from matplotlib.ticker import MaxNLocator

        yticks = [
            float(t)
            for t in MaxNLocator(nbins=5).tick_values(ymin, ymax)
            if ymin <= t <= ymax
        ]
        if 0.0 not in yticks:
            yticks = sorted(yticks + [0.0])
        ylabels = ["ref" if t == 0 else f"{t:+.0f}%" for t in yticks]
        mode = f"% improvement vs {reference}   (0 = ref dashed, outward = better)"
        return vals_by_model, ymin, ymax, yticks, ylabels, mode

    vals_by_model = {m: np.zeros(len(keys)) for m in models}
    for i, k in enumerate(keys):
        col = np.array([per_model[m][k] for m in models], dtype=float)
        for m, val in zip(models, _normalise(col)):
            vals_by_model[m][i] = val
    return (
        vals_by_model,
        0.0,
        1.0,
        [0.25, 0.5, 0.75, 1.0],
        ["", "", "", ""],
        "0 = best (centre)",
    )


def plot_hexagon(
    per_model: dict[str, dict[str, float]],
    var: str,
    out_dir: str,
    *,
    models: Sequence[str] | None = None,
    reference: str | None = None,
    season: str = "annual",
) -> str | None:
    """
    Render one variable's hexagon PNG from precomputed per-model metrics.

    Parameters
    ----------
    per_model : dict[str, dict[str, float]]
        ``{label: {metric_key: scalar}}`` (e.g. from ``read_hexagon_metrics``).
    var : str
        Variable name (selects the axis set via ``hexagon_axes``).
    out_dir : str
        Directory for the PNG (created if needed).
    models : Sequence[str] | None, optional
        Subset/order of labels to draw (default: every key of ``per_model``).
    reference : str | None, optional
        Label used as the baseline for ``% improvement`` mode; ``None`` uses min-max mode.
    season : str, default "annual"
        Only used for the title and the output file name.

    Returns
    -------
    str | None
        Path of the written PNG, or ``None`` if there was nothing to plot.
    """
    resolved_models = _resolve_hexagon_models(per_model, models, reference)
    if not resolved_models:
        return None

    axes = hexagon_axes(var)
    keys = [k for k, _ in axes]
    labels = [lbl for _, lbl in axes]
    angles = np.linspace(0, 2 * np.pi, len(axes), endpoint=False)
    closed = np.concatenate([angles, angles[:1]])

    vals_by_model, ymin, ymax, yticks, ylabels, mode = _compute_hexagon_radial_data(
        per_model, resolved_models, keys, reference
    )

    fig, ax_raw = plt.subplots(figsize=(6.5, 6.5), subplot_kw={"polar": True})
    ax: Any = ax_raw
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7)
    ax.set_rlabel_position(0)

    cmap = plt.get_cmap("tab10")
    ci = 0
    for m in resolved_models:
        vals = np.concatenate([vals_by_model[m], vals_by_model[m][:1]])
        if reference and m == reference:
            ax.plot(
                closed,
                vals,
                color="0.25",
                lw=2.5,
                ls="--",
                label=f"{m} (ref)",
                zorder=5,
            )
        else:
            ax.plot(closed, vals, color=cmap(ci % 10), lw=2, label=m)
            ax.fill(closed, vals, color=cmap(ci % 10), alpha=0.10)
            ci += 1

    ax.set_title(
        f"{var} — evaluation hexagon\n({season})   {mode}",
        fontsize=12,
        pad=20,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.10), fontsize=9)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"hexagon_{var}_{season}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[hexagon] {out}  (models: {', '.join(resolved_models)})")
    return out


def plot_hexagons(
    paths,
    out,
    variables,
    *,
    reference=None,
    season="annual",
    member_dim="member",
    member_num=0,
):
    """Plot one hexagon per variable for an explicit set of model paths.

    Convenience wrapper over ``read_hexagon_metrics`` + ``plot_hexagon``. The
    models to plot, their labels and their locations all come from ``paths``; no
    directory is searched and no layout is assumed. One PNG per variable is
    written under ``out``.

    Parameters
    ----------
    paths : mapping or sequence
        ``{label: path}`` (or ``(label, path)`` pairs / ``{'label','path'}``
        dicts -- see :func:`normalize_paths`). ``path`` is the model's base
        directory; one variable's stores are read from ``<path>/<var>/``. The
        given order is the plotting order. The ``reference``, when set, must be
        one of these labels.
    out : str
        Output directory for the PNGs.
    variables : iterable of str
        Variables to plot (one hexagon each).
    reference : str, optional
        Label used as the baseline (% improvement mode). None -> min-max mode.
    season : str
        Label only -- used for the title and the output file name. It plays no
        part in locating the data.

    Returns
    -------
    list of str
        Paths of the PNGs written (one per variable that had data).
    """
    by_label = normalize_paths(paths)
    if reference is not None and reference not in by_label:
        raise KeyError(
            f"reference model '{reference}' is not one of the "
            f"labels in paths ({', '.join(by_label)})."
        )

    written = []
    for var in variables:
        per_model = {}
        for label, base in by_label.items():
            sdir = metrics_dir(base, var)
            if os.path.isdir(sdir):
                per_model[label] = read_hexagon_metrics(
                    sdir, var, member_dim=member_dim, member_num=member_num
                )
        if reference and reference not in per_model:
            print(
                f"[hexagon] {var}: reference '{reference}' has no data under "
                f"{metrics_dir(by_label[reference], var)!r} — skipping variable."
            )
            continue
        avail = [m for m in by_label if m in per_model]
        path = plot_hexagon(
            per_model, var, out, models=avail, reference=reference, season=season
        )
        if path is None:
            print(f"[hexagon] {var}: no model directory found — skipping.")
        else:
            written.append(path)
    return written


def _wedge(ax, cx, cy, i, radius, facecolor, edgecolor="white", lw=0.6):
    """Draw wedge ``i`` (0=top, counter-clockwise) of a 6-sided hexagon cell."""
    from matplotlib.patches import Polygon

    a0 = np.radians(90 + i * 60 - 30)
    a1 = np.radians(90 + i * 60 + 30)
    tri = [
        (cx, cy),
        (cx + radius * np.cos(a0), cy + radius * np.sin(a0)),
        (cx + radius * np.cos(a1), cy + radius * np.sin(a1)),
    ]
    ax.add_patch(
        Polygon(tri, closed=True, facecolor=facecolor, edgecolor=edgecolor, lw=lw)
    )


def _collect_scorecard_metrics(
    by_label: dict[str, str],
    rows: list[str],
    variables: Sequence[str],
    member_dim: str | None,
    member_num: int,
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Read fast-track scorecard metrics for every ``(model, variable)`` pair.

    Parameters
    ----------
    by_label : dict[str, str]
        Mapping of model labels to base directories.
    rows : list[str]
        Ordered model row labels.
    variables : Sequence[str]
        Variables to read.
    member_dim : str | None
        Ensemble dimension name in stored metrics.
    member_num : int
        Member index or negative value for mean across members.

    Returns
    -------
    dict[str, dict[str, dict[str, float]]]
        Nested mapping of model -> variable -> metric key -> scalar value.
    """
    metrics: dict[str, dict[str, dict[str, float]]] = {}
    for m in rows:
        metrics[m] = {}
        for var in variables:
            d = metrics_dir(by_label[m], var)
            if os.path.isdir(d):
                keys = [k for k, _ in scorecard_axes(var)]
                metrics[m][var] = {
                    k: _read_metric(d, k, member_dim=member_dim, member_num=member_num)
                    for k in keys
                }
    return metrics


def _collect_scorecard_scales(
    by_label: dict[str, str],
    reference: str,
    variables: Sequence[str],
    scale: str,
    member_dim: str | None,
    member_num: int,
) -> dict[str, dict[str, float]]:
    """
    Compute per-variable wedge denominators and warn about stale reference stores.

    Parameters
    ----------
    by_label : dict[str, str]
        Mapping of model labels to base directories.
    reference : str
        Reference model label.
    variables : Sequence[str]
        Variables plotted in the scorecard.
    scale : str
        Scaling mode (``"variability"`` or ``"relative"``).
    member_dim : str | None
        Ensemble dimension name in stored metrics.
    member_num : int
        Member index or negative value for mean across members.

    Returns
    -------
    dict[str, dict[str, float]]
        Nested mapping of variable -> metric key -> denominator (or ``nan``).
    """
    scales: dict[str, dict[str, float]] = {}
    stale: list[str] = []
    for var in variables:
        d = metrics_dir(by_label[reference], var)
        scales[var] = {
            k: (
                variability_scale(d, k, member_dim=member_dim, member_num=member_num)
                if scale == "variability"
                else np.nan
            )
            for k, _ in scorecard_axes(var)
        }
        if scale == "variability" and not any(
            np.isfinite(v) for v in scales[var].values()
        ):
            stale.append(var)
    if stale:
        print(
            f"[scorecard] no targ_std_field for {', '.join(stale)} -- their "
            "RMSE and bias wedges are left blank. Re-run `ml-eval fast` for "
            f"{reference} on those variables to colour them."
        )
    return scales


def _compute_scorecard_wedge_value(
    mv: dict[str, float] | None,
    rv: dict[str, float] | None,
    key: str,
    scales_var: dict[str, float],
    scale: str,
    clip: float,
) -> float:
    """
    Compute the scaled improvement value for a single hexagon scorecard wedge.

    Parameters
    ----------
    mv : dict[str, float] | None
        Model metric scalars for the current variable, or ``None``.
    rv : dict[str, float] | None
        Reference metric scalars for the current variable, or ``None``.
    key : str
        Metric key for the wedge.
    scales_var : dict[str, float]
        Precomputed variability denominators for the current variable.
    scale : str
        Scaling mode (``"variability"`` or ``"relative"``).
    clip : float
        Colorbar saturation limit in percent.

    Returns
    -------
    float
        Scaled improvement value or ``nan`` when unavailable.
    """
    if mv is None or rv is None:
        return np.nan
    em, er = mv.get(key, np.nan), rv.get(key, np.nan)
    denom, full = scales_var.get(key, np.nan), 100.0
    if not np.isfinite(denom) and (scale == "relative" or key in SCALE_IS_REFERENCE):
        denom, full = er, clip
    if np.isfinite(em) and np.isfinite(denom) and denom != 0:
        return full * (er - em) / denom
    return np.nan


def _draw_scorecard_cell(
    ax: Any,
    row_idx: int,
    col_idx: int,
    var: str,
    mv: dict[str, float] | None,
    rv: dict[str, float] | None,
    scales_var: dict[str, float],
    scale: str,
    clip: float,
    cmap_o: Any,
    norm: Any,
) -> None:
    """
    Draw all six colored wedges for one ``(model, variable)`` scorecard hexagon.

    Parameters
    ----------
    ax : Any
        Matplotlib Axes receiving the hexagon wedges.
    row_idx : int
        Row index corresponding to the model.
    col_idx : int
        Column index corresponding to the variable.
    var : str
        Variable name.
    mv : dict[str, float] | None
        Model metric scalars for ``var``.
    rv : dict[str, float] | None
        Reference metric scalars for ``var``.
    scales_var : dict[str, float]
        Variability scale denominators for ``var``.
    scale : str
        Scaling mode (``"variability"`` or ``"relative"``).
    clip : float
        Saturation clip magnitude.
    cmap_o : Any
        Matplotlib colormap object.
    norm : Any
        Matplotlib Normalize instance.

    Returns
    -------
    None
    """
    radius = 0.46
    nan_color = "0.9"
    cx, cy = col_idx, -row_idx
    for i, (key, _) in enumerate(scorecard_axes(var)):
        val = _compute_scorecard_wedge_value(mv, rv, key, scales_var, scale, clip)
        fc = cmap_o(norm(max(-clip, min(clip, val)))) if np.isfinite(val) else nan_color
        _wedge(ax, cx, cy, i, radius, fc)


def plot_multivar_skill_scorecard(
    paths: Any,
    out: str,
    variables: Iterable[str],
    *,
    reference: str,
    season: str = "annual",
    title: str | None = None,
    scale: str = "variability",
    clip: float | None = None,
    cmap: str = "RdBu",
    filename: str | None = None,
    member_dim: str | None = "member",
    member_num: int = 0,
) -> str:
    """
    Render a model x variable scorecard of six-wedge hexagons.

    Each cell is a hexagon whose six wedges are coloured by how much lower each
    model's error is than ``reference``'s error, scaled either by observed daily
    variability (``scale="variability"``) or by reference error (``scale="relative"``).

    Parameters
    ----------
    paths : Any
        ``{label: path}`` mapping or sequence as in :func:`plot_hexagons`.
    out : str
        Output directory for the PNG.
    variables : Iterable[str]
        Variables (columns).
    reference : str
        Label of the baseline row (must exist in ``paths``).
    season : str, default "annual"
        Label only -- title and output file name.
    title : str | None, optional
        Custom figure title.
    scale : str, default "variability"
        Wedge scaling mode (``"variability"`` or ``"relative"``).
    clip : float | None, optional
        Color saturation limit (defaults per mode via ``DEFAULT_CLIP``).
    cmap : str, default "RdBu"
        Diverging colormap name.
    filename : str | None, optional
        Custom output PNG filename.
    member_dim : str | None, default "member"
        Name of the ensemble dimension in stored metrics.
    member_num : int, default 0
        Realisation index (``>= 0``) or negative for ensemble mean.

    Returns
    -------
    str
        Path of the written PNG.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    if scale not in DEFAULT_CLIP:
        raise ValueError(
            f"scale must be one of {', '.join(sorted(DEFAULT_CLIP))}, got {scale!r}."
        )
    resolved_clip = DEFAULT_CLIP[scale] if clip is None else clip
    var_list = list(variables)

    by_label = normalize_paths(paths)
    if reference not in by_label:
        raise KeyError(
            f"reference model '{reference}' is not one of the "
            f"labels in paths ({', '.join(by_label)})."
        )

    rows = [reference] + [m for m in by_label if m != reference]
    metrics = _collect_scorecard_metrics(
        by_label, rows, var_list, member_dim, member_num
    )
    scales = _collect_scorecard_scales(
        by_label, reference, var_list, scale, member_dim, member_num
    )

    ncols, nrows = len(var_list), len(rows)
    norm = Normalize(-resolved_clip, resolved_clip)
    cmap_o = plt.get_cmap(cmap)

    fig, ax = plt.subplots(figsize=(1.55 * ncols + 3.0, 1.25 * nrows + 3.0))
    for r, m in enumerate(rows):
        for c, var in enumerate(var_list):
            _draw_scorecard_cell(
                ax,
                r,
                c,
                var,
                metrics.get(m, {}).get(var),
                metrics.get(reference, {}).get(var),
                scales[var],
                scale,
                resolved_clip,
                cmap_o,
                norm,
            )

    ax.set_xlim(-0.7, ncols - 0.3)
    ax.set_ylim(-(nrows - 1) - 0.7, 0.7)
    ax.set_aspect("equal")
    ax.set_xticks(range(ncols))
    ax.set_xticklabels([v.upper() for v in var_list])
    ax.set_yticks([-r for r in range(nrows)])
    ax.set_yticklabels(rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    sm = ScalarMappable(norm=norm, cmap=cmap_o)
    sm.set_array([])
    variability = scale == "variability"
    cb = fig.colorbar(
        sm, ax=ax, fraction=0.025, pad=0.02, extend="both" if variability else "min"
    )
    cb.set_label(
        (
            f"error vs {reference}, % of observed daily variability"
            if variability
            else f"% error improvement vs {reference}"
        )
        + "  (+ = better, − = worse)"
    )

    head = title or f"Scorecard — {season}"
    formula = (
        r"value = 100 × (E$_{ref}$ − E$_{model}$) / σ   "
        "[σ = observed daily std of the truth;  Bias lag-1 corr, Bias R01 and "
        r"RALSD have no σ: relative change, ±100% fills the bar]"
        if variability
        else r"value = 100 × (E$_{ref}$ − E$_{model}$) / E$_{ref}$   "
        "[% change in error vs ref;  +100% = 100% lower error,  −100% = double error]"
    )
    ax.set_title(
        f"{head}\nreference: {reference}\n"
        "wedges — upper: RMSE, Bias lag-1 corr, RALSD   "
        "lower: Bias P01, Bias mean, Bias P99   (PR lower: Bias R01, Bias SDII, Bias Rx1day)\n"
        + formula
        + f"\ncolour saturates at ±{resolved_clip:g}",
        fontsize=10,
    )

    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, filename or f"scorecard_{season}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[scorecard] {path}  (models: {', '.join(rows)})")
    return path
