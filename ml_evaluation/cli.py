# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Callable
import os
from typing import Any

import click
import numpy as np
import xarray as xr
from ml_evaluation.evaluation.diagnostics import (
    bias_index,
    rmse_index,
    corr_index,
    psd,
    ralsd,
    calc_pdf_metric_xr,
    calc_histdata_xr,
    bias_multivariable_correlation,
    bs_xr,
    crps_xr,
    mean_spread_skill_ratio,
    compute_sal_xr,
    compute_sfss2D_xr,
    temporal_psd,
    temporal_lsd,
    temporal_coherence,
    calc_bivariate_pdf_metric_xr,
)
import ml_evaluation.evaluation.indices as indices
from ml_evaluation.evaluation.utils import filter_by_monthseason
from ml_evaluation.evaluation.signal import (
    canonicalize_units,
    compute_signal,
    snap_grid,
)
from ml_evaluation.io import (
    dask_default_params,
    dask_scaled_params,
    load_dataset,
    write_json,
    write_netcdf,
    write_zarr,
    write_zarr_many,
)
from ml_evaluation.transformations import (
    PRECIP_DAILY_UNITS,
    PRECIP_FLUX_UNITS,
    align_dims,
    convert_threshold_units,
    spatial_dims,
    spatial_dims_present,
    standardize_precip_units,
    ensure_member_coords,
)

BENCHMARK_MEMBER_SEED = 42

_MSG_USING_DASK: str = "Using dask"
_MSG_PR_MM_TO_FLUX: str = (
    "WARNING: pr converted x1 from mm/day to kg/m2/s to match target"
)
_MSG_PR_FLUX_TO_MM: str = (
    "WARNING: pr converted x1 from kg/m2/s to mm/day to match target"
)
_MSG_COMBINING_SAVING: str = "Combining and saving metrics..."
_NON_NEGATIVE_VARS: frozenset[str] = frozenset({"pr", "hurs", "rlds", "rsds"})
_PR_UNITS_BY_KIND: dict[str, str] = {"flux": "kg m-2 s-1", "daily": "mm/day"}


def _get_output_path(base: str, default_name: str) -> str:
    """
    Construct the output path based on a base path and a default filename.

    If the base path is an existing directory, the default filename is appended.
    If the base path ends with '.zarr', it is used directly as the output path.
    Otherwise, the base path is treated as a prefix, and the default filename
    is appended.

    Parameters
    ----------
    base : str
        The base output directory, file prefix, or final Zarr store path.
    default_name : str
        The default filename to append if `base` is a directory or prefix.

    Returns
    -------
    str
        The constructed file path or Zarr store path.
    """
    if os.path.isdir(base):
        return os.path.join(base, default_name)
    if base.endswith((".zarr", ".json")):
        return base
    return f"{base}_{default_name}"


def _merge_var2(
    ds: xr.Dataset,
    path: str,
    var: str,
    var2: str,
    use_dask: bool,
) -> xr.Dataset:
    """
    Combine ``var`` from ``ds`` with ``var2`` loaded from a separate file.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing ``var``.
    path : str
        Path to the NetCDF file containing ``var2``.
    var : str
        Name of the first variable (kept from ``ds``).
    var2 : str
        Name of the second variable (taken from ``path``).
    use_dask : bool
        Whether to load ``path`` with Dask chunking.

    Returns
    -------
    xr.Dataset
        Dataset with both ``var`` and ``var2``.

    Raises
    ------
    ValueError
        If the coordinates of the two files do not match exactly.
    """
    ds2 = load_dataset(path, chunks="auto" if use_dask else None)
    return xr.merge(
        [ds[[var]], ds2[[var2]]],
        join="exact",
        compat="override",
        combine_attrs="override",
    )


def _select_member(ds, var: str, member_num: int | None):
    """
    Reduce a member/ensemble dimension of a single source before the signal.

    ``member_num >= 0`` selects that member by integer position; ``-1`` or None
    leave the data unchanged so ``compute_signal`` collapses any member dimension
    to the ensemble mean. A no-op (with a warning) when no member-like dimension
    (any dim other than time/lat/lon) exists.

    Parameters
    ----------
    ds : xr.Dataset
        Single-source dataset (already reduced to the target variable).
    var : str
        Variable name whose dimensions are inspected.
    member_num : int | None
        Member selector (see above).

    Returns
    -------
    xr.Dataset
        The dataset, optionally subset to a single member.
    """
    if member_num is None or member_num < 0:
        return ds
    reduced = ("time",) + spatial_dims_present(ds, var)
    extra = [d for d in ds[var].dims if d not in reduced]
    if not extra:
        click.echo("WARNING: --member-num ignored (no member dimension in data)")
        return ds
    return ds.isel({extra[0]: member_num})


def _maybe_start_dask(
    use_dask: bool,
    params: dict[str, Any] | None = None,
    announce_workers: bool = False,
) -> Any:
    """
    Start a Dask distributed client when ``use_dask`` is enabled.

    Parameters
    ----------
    use_dask : bool
        Whether to start a local Dask distributed cluster.
    params : dict[str, Any] | None, optional
        Optional Dask cluster kwargs. Defaults to ``dask_default_params``.
    announce_workers : bool, optional
        If True, log the configured worker count in the echo message.

    Returns
    -------
    Any
        Active ``dask.distributed.Client`` instance, or ``None`` when disabled.
    """
    if not use_dask:
        return None
    from dask.distributed import Client

    cfg = params if params is not None else dask_default_params
    client = Client(**cfg)
    # Close the client (and the LocalCluster it owns) when the Click command
    # finishes, whether it returns normally or raises. Outside a Click context
    # (e.g. direct calls from tests) the caller is responsible for closing it.
    ctx = click.get_current_context(silent=True)
    if ctx is not None:
        ctx.call_on_close(client.close)
    if announce_workers:
        click.echo(f"{_MSG_USING_DASK} ({cfg['n_workers']} workers)")
    else:
        click.echo(_MSG_USING_DASK)
    return client


def _pr_units_kind(units: Any) -> str | None:
    """
    Classify a ``pr`` ``units`` label as ``"flux"``, ``"daily"`` or None.

    None means the label is missing or not one of the recognised spellings
    (:data:`PRECIP_FLUX_UNITS`, :data:`PRECIP_DAILY_UNITS`).
    """
    label = "" if units is None else str(units).strip().lower()
    if label in PRECIP_FLUX_UNITS:
        return "flux"
    if label in PRECIP_DAILY_UNITS:
        return "daily"
    return None


def _warn_pr_units_label(name: str, units: Any, max_value: float) -> None:
    """
    Warn when a ``pr`` units label disagrees with the magnitude of the data.

    Daily amounts (mm/day) reach well above 1 and fluxes (kg m-2 s-1) stay far
    below it, so a maximum above 1 under a flux label, or below 1 under a
    daily label, suggests the label is wrong. Unrecognised or missing labels,
    and data whose maximum is NaN, 0 (all dry) or exactly 1, are not judged.

    Parameters
    ----------
    name : str
        Dataset name used in the message (e.g. ``"x0"``).
    units : Any
        The ``units`` attribute of the ``pr`` variable, or None.
    max_value : float
        Maximum of the ``pr`` data.
    """
    kind = _pr_units_kind(units)
    if kind is None or not max_value > 0 or max_value == 1:
        return
    looks_like = "daily" if max_value > 1 else "flux"
    if looks_like != kind:
        click.echo(
            f"WARNING: {name} pr is labelled '{units}', but its maximum "
            f"({max_value:.3g}) suggests {_PR_UNITS_BY_KIND[looks_like]}: "
            "the units label may be wrong"
        )


def _harmonize_pr_units(
    x0_ds: xr.Dataset,
    x1_ds: xr.Dataset,
    var_names: tuple[str, ...],
) -> None:
    """
    Convert ``x1_ds['pr']`` units to match ``x0_ds['pr']`` when they differ.

    The units are told apart by magnitude (a maximum above or below 1), not by
    the ``units`` attribute, so a wrong label cannot cause a wrong conversion.
    The labels are still read: a warning is printed for each dataset whose
    label disagrees with the magnitude of its data. After a conversion, x1's
    ``units`` attribute is set to the units it was converted to.

    Both maxima are computed in a single pass. Call it after
    :func:`align_dims`, so only the aligned time steps and the selected member
    are read, but before any season filter, which could leave too few wet days
    for the magnitude test.

    Parameters
    ----------
    x0_ds : xr.Dataset
        Reference dataset.
    x1_ds : xr.Dataset
        Prediction dataset updated in place when ``'pr'`` units mismatch.
    var_names : tuple[str, ...]
        Variable names being evaluated.

    Returns
    -------
    None
    """
    if "pr" not in var_names:
        return
    import dask

    x0_max, x1_max = (
        float(m) for m in dask.compute(x0_ds["pr"].max(), x1_ds["pr"].max())
    )
    _warn_pr_units_label("x0", x0_ds["pr"].attrs.get("units"), x0_max)
    _warn_pr_units_label("x1", x1_ds["pr"].attrs.get("units"), x1_max)

    if x1_max > 1 and x0_max < 1:
        click.echo(_MSG_PR_MM_TO_FLUX)
        x1_ds["pr"] = x1_ds["pr"] / 86400.0
        x1_ds["pr"].attrs["units"] = _PR_UNITS_BY_KIND["flux"]
    elif x1_max < 1 and x0_max > 1:
        click.echo(_MSG_PR_FLUX_TO_MM)
        x1_ds["pr"] = x1_ds["pr"] * 86400.0
        x1_ds["pr"].attrs["units"] = _PR_UNITS_BY_KIND["daily"]


def _clip_physical_bounds(
    ds: xr.Dataset,
    var_names: tuple[str, ...],
    label: str = "pred",
) -> None:
    """
    Clip physically bounded variables to valid non-negative or ``<= 100`` ranges.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset whose variables are clipped in place.
    var_names : tuple[str, ...]
        Variable names to check.
    label : str, optional
        Dataset label printed in warning messages (default ``"pred"``).

    Returns
    -------
    None
    """
    for var_name in var_names:
        if var_name in _NON_NEGATIVE_VARS and ds[var_name].min() < 0:
            click.echo(f"WARNING: {label} {var_name} has neg values: clip to min 0.0")
            ds[var_name] = ds[var_name].clip(min=0.0)
        if var_name == "hurs" and ds[var_name].max() > 100:
            click.echo(
                f"WARNING: {label} {var_name} has values > 100: clip to max 100.0"
            )
            ds[var_name] = ds[var_name].clip(max=100.0)


def _load_and_prepare_univariate_pair(
    x0: str,
    x1: str,
    var: str,
    member_num: int | None,
    use_dask: bool,
    season_prefilter: str | None = None,
) -> tuple[xr.Dataset, xr.Dataset, str | None, tuple[str, str], float, float]:
    """
    Load, harmonize, clip, and align a univariate ``(x0, x1)`` pair.

    Parameters
    ----------
    x0 : str
        Reference dataset path or glob pattern.
    x1 : str
        Prediction dataset path or glob pattern.
    var : str
        Variable name to select and prepare.
    member_num : int | None
        Optional ensemble member selector passed to ``align_dims``.
    use_dask : bool
        Whether Dask auto-chunking is enabled.
    season_prefilter : str | None, optional
        Optional season/month filter applied after dimension alignment.

    Returns
    -------
    tuple[xr.Dataset, xr.Dataset, str | None, tuple[str, str], float, float]
        Tuple of ``(x0_ds, x1_ds, member_dim, sdims, scale, shift)``.
    """
    chunks = "auto" if use_dask else None
    click.echo(f"Loading reference: {x0}")
    x0_ds = load_dataset(x0, chunks=chunks)[[var]]
    click.echo(f"Loading prediction: {x1}")
    x1_ds = load_dataset(x1, chunks=chunks)[[var]]

    _clip_physical_bounds(x1_ds, (var,))

    x0_ds, x1_ds, member_dim = align_dims(x0_ds, x1_ds, member=member_num)
    _harmonize_pr_units(x0_ds, x1_ds, (var,))
    sdims = spatial_dims(x1_ds, var)

    if season_prefilter is not None:
        click.echo(f"Filtering data to season/month '{season_prefilter}'...")
        x0_ds = filter_by_monthseason(x0_ds, season_prefilter)
        x1_ds = filter_by_monthseason(x1_ds, season_prefilter)

    scale, shift = convert_threshold_units(x0_ds, var)
    return x0_ds, x1_ds, member_dim, sdims, scale, shift


def _prepare_benchmark_members(
    x0_ds: xr.Dataset,
    x1_ds: xr.Dataset,
    max_members: int,
) -> tuple[xr.Dataset, int, list[int] | None, int]:
    """
    Select a reproducible random member subset for benchmark evaluation.

    Parameters
    ----------
    x0_ds : xr.Dataset
        Reference dataset.
    x1_ds : xr.Dataset
        Prediction dataset.
    max_members : int
        Maximum number of ensemble members to draw.

    Returns
    -------
    tuple[xr.Dataset, int, list[int] | None, int]
        Updated ``x1_ds``, original ``n_members``, list of selected member
        indices (or ``None``), and position of the single member within the subset.
    """
    extra_dims = set(x1_ds.dims) - set(x0_ds.dims)
    member_dim = extra_dims.pop() if len(extra_dims) == 1 else None
    n_members = x1_ds.sizes[member_dim] if member_dim is not None else 1
    members: list[int] | None = None
    single_pos = 0

    if member_dim is not None and n_members > 1:
        rng = np.random.default_rng(BENCHMARK_MEMBER_SEED)
        order = rng.permutation(n_members)
        subset = np.sort(order[:max_members])
        single_pos = int(np.searchsorted(subset, order[0]))
        x1_ds = x1_ds.isel({member_dim: subset})
        members = subset.tolist()
        click.echo(f"Members used: {members} (single member: {int(order[0])})")
    elif member_dim is not None and n_members == 1:
        members = [0]
        x1_ds = x1_ds.squeeze(member_dim, drop=True)

    return x1_ds, n_members, members, single_pos


def _compute_prob_sweep(
    x0_ds: xr.Dataset,
    x1_ds: xr.Dataset,
    var: str,
    season: str | None,
    sdims: tuple[str, str],
    member_dim: str | None,
    sizes: list[int] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Run probabilistic evaluation either on the full ensemble or over sub-ensemble sizes.

    Parameters
    ----------
    x0_ds : xr.Dataset
        Reference dataset.
    x1_ds : xr.Dataset
        Prediction dataset.
    var : str
        Variable name.
    season : str | None
        Optional season/month selector.
    sdims : tuple[str, str]
        Spatial dimension names.
    member_dim : str | None
        Standardized ensemble member dimension name.
    sizes : list[int] | None
        Sub-ensemble sizes to sweep, or ``None`` for a single full-ensemble pass.

    Returns
    -------
    tuple[dict[str, Any], dict[str, Any]]
        Tuple of ``(metrics_field, metrics_float)`` bundles.
    """
    if sizes is None:
        nmem = x1_ds.sizes[member_dim] if member_dim is not None else 1
        return _prob_metrics(x0_ds, x1_ds, var, season, sdims, nmem)

    assert member_dim is not None
    available = x1_ds.sizes[member_dim]
    scored: list[int] = []
    for n in sizes:
        if n > available:
            click.echo(
                f"WARNING: --n-members {n} > {available} available; "
                f"using all {available}"
            )
            n = available
        if n not in scored:
            scored.append(n)

    field_bundles, float_bundles = [], []
    for n in scored:
        click.echo(f"--- scoring the first {n} member(s) of x1 ---")
        sub = x1_ds.isel({member_dim: slice(0, n)})
        f_bundle, s_bundle = _prob_metrics(x0_ds, sub, var, season, sdims, n)
        field_bundles.append(f_bundle)
        float_bundles.append(s_bundle)

    click.echo(f"Stacking {len(scored)} ensemble size(s) along 'n_members'...")
    return (
        _stack_over_n_members(field_bundles, scored),
        _stack_over_n_members(float_bundles, scored),
    )


def _resolve_calday_threshold_paths(
    var: str,
    thresh_path_90p: str,
    thresh_path_10p: str,
    thresh_path_pred_90p: str | None,
    thresh_path_pred_10p: str | None,
) -> tuple[str, str, str, str]:
    """
    Validate existence of calendar-day threshold NetCDF files and resolve defaults.

    Parameters
    ----------
    var : str
        Variable name for error messages.
    thresh_path_90p : str
        Reference 90th percentile file path.
    thresh_path_10p : str
        Reference 10th percentile file path.
    thresh_path_pred_90p : str | None
        Optional prediction 90th percentile file path.
    thresh_path_pred_10p : str | None
        Optional prediction 10th percentile file path.

    Returns
    -------
    tuple[str, str, str, str]
        Validated ``(targ_90p, pred_90p, targ_10p, pred_10p)`` paths.
    """
    if not os.path.isfile(thresh_path_90p) or not os.path.isfile(thresh_path_10p):
        msg = (
            f"Target threshold files do not exist: {thresh_path_90p}; {thresh_path_10p}. "
            f"Use track cdquantiles to compute these for variable {var}."
        )
        click.echo(msg)
        raise ValueError(msg)

    resolved_preds: list[str] = []
    for pred_path, default_path in (
        (thresh_path_pred_90p, thresh_path_90p),
        (thresh_path_pred_10p, thresh_path_10p),
    ):
        if isinstance(pred_path, str):
            if not os.path.isfile(pred_path):
                msg = (
                    f"Pred threshold file doesn't exist: {pred_path}. "
                    f"Use track cdquantiles to compute this for variable {var}."
                )
                click.echo(msg)
                raise ValueError(msg)
            resolved_preds.append(pred_path)
        else:
            resolved_preds.append(default_path)

    return thresh_path_90p, resolved_preds[0], thresh_path_10p, resolved_preds[1]


def _single_realisation_threshold(
    threshold: xr.Dataset, var: str, path: str, member_num: int | None = None
) -> xr.Dataset:
    """
    Reduce a threshold to a single realisation.

    A threshold should only have ``dayofyear`` and the horizontal dimensions.
    Per-member thresholds (from ``cdquantiles --pool-members False``) are
    reduced to one member: the target has a single realisation, so comparing
    it with one threshold per prediction member would not be like for like,
    and broadcasting them against the data takes a lot of memory.

    The member kept is ``member_num`` (by position, as ``--member-num``
    selects the data member) if it matches: ``member_num >= 0``, the
    threshold has a single dimension with more than one member, and
    ``member_num`` is within its size. Otherwise the first member is kept,
    with a warning. Size-1 extra dimensions are dropped.

    Parameters
    ----------
    threshold : xr.Dataset
        Threshold dataset as loaded from ``path``.
    var : str
        Variable name.
    path : str
        Path of the threshold file, for the messages.
    member_num : int | None, optional
        Member of the data being evaluated (``--member-num``); None or -1
        (ensemble mean) keep the first member.

    Returns
    -------
    xr.Dataset
        ``threshold`` at the selected position of every extra dimension, with
        those dimensions dropped.
    """
    keep = {"dayofyear", *spatial_dims_present(threshold, var)}
    extra = [d for d in threshold[var].dims if d not in keep]
    if not extra:
        return threshold
    select = {d: 0 for d in extra}
    multi = {d: threshold.sizes[d] for d in extra if threshold.sizes[d] > 1}
    if not multi:
        click.echo(f"Dropping size-1 dimensions {extra} from threshold file {path}")
        return threshold.isel(select, drop=True)

    if member_num is not None and member_num >= 0 and len(multi) == 1:
        dim, size = next(iter(multi.items()))
        if member_num < size:
            click.echo(
                f"Threshold file {path} has one threshold per member "
                f"({dim}: {size}); using member {member_num} to match "
                "--member-num."
            )
            select[dim] = member_num
            return threshold.isel(select, drop=True)

    reason = ""
    if member_num is not None and member_num >= 0:
        reason = f" (--member-num {member_num} has no matching threshold member)"
    click.echo(
        f"WARNING: threshold file {path} has more than one realisation "
        f"(dimensions {multi}), but cdextremes uses a single threshold "
        f"field, as for the target. Using the first member only{reason}; "
        "compute it with cdquantiles --pool-members True (the default) to "
        "pool the members instead, or pass --member-num to pick one."
    )
    return threshold.isel(select, drop=True)


def _load_calday_threshold_pair(
    targ_path: str,
    pred_path: str,
    var: str,
    targ_calendar: str | None = None,
    pred_calendar: str | None = None,
    member_num: int | None = None,
) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Load and align a target/prediction calendar-day percentile threshold pair.

    Each threshold is reduced to a single realisation, with no member
    dimension (see :func:`_single_realisation_threshold`): the prediction
    threshold is applied to every prediction member, as the target threshold
    is to the target. A per-member prediction threshold is reduced to the
    member matching ``member_num`` if there is one, else its first member.

    Threshold files have no time axis: their calendar is inferred from the
    length of ``dayofyear`` and, when a data calendar is given, converted to
    suit it (see :func:`indices.match_threshold_calendar`).

    Parameters
    ----------
    targ_path : str
        Target threshold NetCDF path.
    pred_path : str
        Prediction threshold NetCDF path.
    var : str
        Variable name.
    targ_calendar : str | None, optional
        Calendar of the target data; None leaves the target threshold as is.
    pred_calendar : str | None, optional
        Calendar of the prediction data; None leaves the prediction threshold
        as is.
    member_num : int | None, optional
        Prediction member evaluated (``--member-num``), used to pick the
        matching member of a per-member prediction threshold.

    Returns
    -------
    tuple[xr.Dataset, xr.Dataset]
        Aligned ``(target_threshold, pred_threshold)`` datasets.
    """
    targ_ds = load_dataset(targ_path, chunks=None)
    click.echo(f"Loaded target threshold file: {targ_path}")
    targ_ds = _single_realisation_threshold(targ_ds, var, targ_path)
    if len(targ_ds[var].dims) < 3:
        click.echo(
            f"WARNING: expected at least 3 dimensions but got: {targ_ds[var].dims}"
        )

    pred_ds = load_dataset(pred_path, chunks=None)
    click.echo(f"Loaded pred threshold file: {pred_path}")
    pred_ds = _single_realisation_threshold(
        pred_ds, var, pred_path, member_num=member_num
    )
    if len(pred_ds[var].dims) < 3:
        click.echo(
            f"WARNING: expected at least 3 dimensions but got: {pred_ds[var].dims}"
        )

    if targ_calendar is not None:
        click.echo(f"Checking target threshold against the {targ_calendar!r} calendar")
        targ_ds = indices.match_threshold_calendar(targ_ds, targ_calendar)
    if pred_calendar is not None:
        click.echo(f"Checking pred threshold against the {pred_calendar!r} calendar")
        pred_ds = indices.match_threshold_calendar(pred_ds, pred_calendar)

    targ_ds, pred_ds, _ = align_dims(targ_ds, pred_ds)
    return targ_ds, pred_ds


def _format_day_ranges(days: np.ndarray) -> str:
    """Write sorted integer days as compact ranges, e.g. ``"1-3, 7, 10-12"``."""
    values = [int(x) for x in days]
    if not values:
        return ""
    parts: list[str] = []
    start = prev = values[0]
    for d in values[1:]:
        if d == prev + 1:
            prev = d
            continue
        parts.append(f"{start}" if start == prev else f"{start}-{prev}")
        start = prev = d
    parts.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ", ".join(parts)


def _warn_threshold_nan_days(
    threshold: xr.Dataset,
    data: xr.Dataset,
    var: str,
    season: str | None,
    label: str,
) -> None:
    """
    Warn if ``data`` needs threshold days that are NaN over the whole grid.

    Parameters
    ----------
    threshold : xr.Dataset
        Day-of-year threshold applied to ``data``.
    data : xr.Dataset
        Daily data the threshold is applied to.
    var : str
        Variable name.
    season : str | None
        Season/month the metrics are computed for; only its days are checked.
    label : str
        Name of the threshold for the message, e.g. ``"target 90p"``.
    """
    if "time" not in data.dims or "dayofyear" not in threshold.dims:
        return
    time = filter_by_monthseason(data, season)["time"]
    days, n_steps = indices.threshold_nan_days(threshold, time, var=var)
    if len(days) == 0:
        return
    msg = (
        f"WARNING: the {label} threshold is NaN over the whole grid on "
        f"{len(days)} days of year the data needs "
        f"(dayofyear {_format_day_ranges(days)}; "
        f"{n_steps} of {time.size} time steps). No events are counted on "
        "these days, which biases the metrics low; the threshold was probably "
        "computed from data that did not cover them."
    )
    if threshold.sizes["dayofyear"] == 366:
        msg += (
            " Days are numbered on a leap year (60 = 29 Feb, 61 = 1 Mar, "
            "366 = 31 Dec)."
        )
    click.echo(msg)


def _warn_threshold_year_gaps(
    threshold: xr.Dataset,
    calendar: str | None,
    var: str,
    label: str,
) -> None:
    """
    Warn if a newly computed threshold has no value on some days of the year.

    Parameters
    ----------
    threshold : xr.Dataset
        Day-of-year threshold from :func:`indices.calday_quantile`.
    calendar : str | None
        Calendar of the data the threshold was computed from; None skips the
        check.
    var : str
        Variable name.
    label : str
        Name of the threshold for the message, e.g. ``"90p"``.
    """
    if calendar is None or "dayofyear" not in threshold.dims:
        return
    nan_days, absent = indices.threshold_year_gaps(threshold, calendar, var=var)
    if nan_days.size == 0 and absent.size == 0:
        return
    gaps = []
    if nan_days.size:
        gaps.append(
            f"is NaN over the whole grid on {nan_days.size} days of year "
            f"(dayofyear {_format_day_ranges(nan_days)})"
        )
    if absent.size:
        gaps.append(
            f"has no values for {absent.size} days of year "
            f"(dayofyear {_format_day_ranges(absent)})"
        )
    msg = (
        f"WARNING: the {label} threshold {' and '.join(gaps)}, probably because "
        "the input data does not cover them. cdextremes counts no events on "
        "NaN days (and fails on days with no values), so restrict its data to "
        "the days covered, e.g. with --season."
    )
    if threshold.sizes["dayofyear"] == 366:
        msg += (
            " Days are numbered on a leap year (60 = 29 Feb, 61 = 1 Mar, "
            "366 = 31 Dec)."
        )
    click.echo(msg)


def _data_calendar(ds: xr.Dataset) -> str | None:
    """The calendar of ``ds``'s time axis, or None if it has no dated time axis."""
    if "time" not in ds.dims:
        return None
    try:
        return str(ds["time"].dt.calendar)
    except (AttributeError, TypeError):  # time not decoded as dates
        return None


def _compute_calday_tail_metrics(
    x0_ds: xr.Dataset,
    x1_ds: xr.Dataset,
    targ_thresh: xr.Dataset,
    pred_thresh: xr.Dataset,
    var: str,
    season: str | None,
    *,
    relation: str,
    tail_label: str,
    spell_index_label: str,
) -> dict[str, Any]:
    """
    Compute exceedance frequency, WSDI/CSDI, and max-spell metrics for one tail.

    Parameters
    ----------
    x0_ds : xr.Dataset
        Reference dataset.
    x1_ds : xr.Dataset
        Prediction dataset.
    targ_thresh : xr.Dataset
        Target calendar-day threshold dataset.
    pred_thresh : xr.Dataset
        Prediction calendar-day threshold dataset.
    var : str
        Variable name.
    season : str | None
        Optional season/month selector.
    relation : str
        Comparison operator (``"gt"`` for upper tail or ``"lt"`` for lower tail).
    tail_label : str
        Tail suffix (``"90p"`` or ``"10p"``).
    spell_index_label : str
        Spell frequency index prefix (``"WSDI"`` or ``"CSDI"``).

    Returns
    -------
    dict[str, Any]
        Mapping of diagnostic field names to computed Datasets.
    """
    x0_kw = {"threshold": targ_thresh}
    x1_kw = {"threshold": pred_thresh}

    click.echo(
        f"Computing Bias of freq {relation} {tail_label} cal_day percentile: field..."
    )
    biasf_freq, targf_freq, predf_freq = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.ann_freq_wrt_array,
        x0_index_kwargs=x0_kw,
        x1_index_kwargs=x1_kw,
        relation=relation,
        cmean=True,
        output_index=True,
    )

    click.echo(
        f"Computing Bias of {spell_index_label} "
        "(freq of days in spell of length > 6): field..."
    )
    biasf_sdi, targf_sdi, predf_sdi = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.ann_spellfreq_wrt_array,
        x0_index_kwargs=x0_kw,
        x1_index_kwargs=x1_kw,
        min_length=6,
        relation=relation,
        cmean=True,
        output_index=True,
    )

    click.echo("Computing Bias of max spell duration index (over time): field...")
    biasf_spell, targf_spell, predf_spell = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.ann_maxspell_wrt_array,
        x0_index_kwargs=x0_kw,
        x1_index_kwargs=x1_kw,
        relation=relation,
        cmean=True,
        output_index=True,
    )

    return {
        f"bias_freq{tail_label}_field": biasf_freq,
        f"bias_{spell_index_label}{tail_label}_field": biasf_sdi,
        f"bias_spell{tail_label}_field": biasf_spell,
        f"targ_freq{tail_label}_field": targf_freq,
        f"pred_freq{tail_label}_field": predf_freq,
        f"targ_{spell_index_label}{tail_label}_field": targf_sdi,
        f"pred_{spell_index_label}{tail_label}_field": predf_sdi,
        f"targ_spell{tail_label}_field": targf_spell,
        f"pred_spell{tail_label}_field": predf_spell,
    }


@click.group()
def main() -> None:
    """
    Evaluation CLI for Machine Learning Regional Climate Models.

    Provides commands to run fast-track and slow-track evaluation workflows
    to compare downscaled climate predictions against reference data.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    pass


def _compose_options(
    *decorators: Callable[[Callable[..., Any]], Callable[..., Any]],
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """
    Combine multiple Click option decorators into a single reusable decorator.

    Parameters
    ----------
    *decorators : Callable[[Callable[..., Any]], Callable[..., Any]]
        Click option decorators applied in top-to-bottom declaration order.

    Returns
    -------
    Callable[[Callable[..., Any]], Callable[..., Any]]
        Composed decorator applying all supplied Click options.
    """

    def _apply(func: Callable[..., Any]) -> Callable[..., Any]:
        for dec in reversed(decorators):
            func = dec(func)
        return func

    return _apply


_OPT_X0 = click.option(
    "--x0",
    required=True,
    type=click.Path(exists=True),
    help="Path to ground-truth NetCDF file.",
)
_OPT_X1 = click.option(
    "--x1",
    required=True,
    type=click.Path(exists=True),
    help="Path to predictions NetCDF file.",
)
_OPT_VAR = click.option(
    "--var", required=True, type=str, help="Variable name to evaluate."
)
_OPT_OUTPUT_ZARR = click.option(
    "--output",
    required=True,
    type=str,
    help="Directory or file path for the output Zarr results.",
)
_OPT_SEASON = click.option(
    "--season",
    type=str,
    default=None,
    help="Optional season/month to filter (e.g., DJF, MAM, JJA, SON, JAN).",
)
_OPT_MEMBER_NUM = click.option(
    "--member-num",
    type=int,
    default=None,
    help="Option to load just a single member (for ensemble predictions).",
)
_OPT_RUNTIME = click.option(
    "--use-dask",
    type=bool,
    default=True,
    show_default=True,
    help="Use a Dask distributed client for parallel processing; "
    "pass False to run without Dask.",
)
_OPT_STANDARD_PAIR = _compose_options(
    _OPT_X0,
    _OPT_X1,
    _OPT_VAR,
    _OPT_OUTPUT_ZARR,
    _OPT_SEASON,
    _OPT_MEMBER_NUM,
    _OPT_RUNTIME,
)


@main.command()
@_OPT_STANDARD_PAIR
def fast(
    x0: str,
    x1: str,
    var: str,
    output: str,
    season: str | None,
    member_num: int | None,
    use_dask: bool,
) -> None:
    """
    Run the fast-track evaluation workflow.

    Computes RMSE, RAPSD, and Bias of various indices for x1 wrt x0
    for the specified variable and optionally filters by season.

    Parameters
    ----------
    x0 : str
        Path to ground-truth NetCDF file.
    x1 : str
        Path to predictions NetCDF file.
    var : str
        Variable name to evaluate.
    output : str
        Directory, file prefix, or final Zarr store path.
    season : str | None
        Optional season or month standard name.
    member_num : int | None
        Option to evaluate a single member or the ensemble mean.
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        Ignored (with a warning) if x1 has no member dimension.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    _client = _maybe_start_dask(use_dask)

    click.echo(f"Running fast-track evaluation for variable '{var}'...")
    x0_ds, x1_ds, member_dim, sdims, scale, shift = _load_and_prepare_univariate_pair(
        x0, x1, var, member_num, use_dask
    )

    # -------------------
    # RMSE
    # -------------------

    # Compute RMSE of daily data (over time): field
    click.echo("Computing RMSE of daily data (over time): field...")
    rmsef_ds = rmse_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        dim="time",
    )

    # Compute RMSE of daily data (over time, lat, lon): float
    click.echo("Computing RMSE of daily data (over time, lat, lon): float..")
    rmse_ds = rmse_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        dim=("time", *sdims),
    )

    # -------------------
    # Bias
    # -------------------
    # Compute Bias of Mean (over time): field
    click.echo("Computing Bias of Mean (over time): field...")
    biasf_ds, targf_mean_ds, predf_mean_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.mean,
        output_index=True,
    )

    # Compute Bias of 99th percentile (over time): field
    click.echo("Computing Bias of 99th percentile (over time): field...")
    biasf_p99_ds, targf_p99_ds, predf_p99_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.season_quantile,
        q=0.99,
        output_index=True,
    )

    # Compute Bias of 1th percentile (over time): field
    click.echo("Computing Bias of 1th percentile (over time): field...")
    biasf_p1_ds, targf_p1_ds, predf_p1_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.season_quantile,
        q=0.01,
        output_index=True,
    )

    # Compute Bias of lag-1 day autocorrelation (over time): field
    click.echo("Computing Bias of lag-1 day autocorrelation (over time): field...")
    biasf_acorr_ds, targf_acorr_ds, predf_acorr_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.lag1_corr,
        output_index=True,
    )

    # Compute Bias of annual max (over time): field
    # **precip Rx1day fast track; temperature TXx, TNx slow track?
    click.echo("Computing Bias of annual max (over time): field...")
    biasf_max1day_ds, targf_max1day_ds, predf_max1day_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.ann_extrema,
        maxmin="max",
        cmean=True,
        output_index=True,
    )

    # Compute Bias of annual min (over time): field
    # **temperature TXn, TNn slow track? Precip not useful
    click.echo("Computing Bias of annual min (over time): field...")
    biasf_min1day_ds, targf_min1day_ds, predf_min1day_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.ann_extrema,
        maxmin="min",
        cmean=True,
        output_index=True,
    )

    # -------------------
    # RAPSD
    # -------------------

    # Compute PSD and RALSD including normalised version
    click.echo("Computing Power Spectral Density (PSD) (over lat, lon)...")
    psd_x0, psd_x1 = psd(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        norm_psd=False,
        cutoff=True,
        method="wavenumber",
    )
    psdnorm_x0, psdnorm_x1 = psd(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        norm_psd=True,
        cutoff=True,
        method="wavenumber",
    )

    click.echo("Computing Radially Averaged Log Spectral Distance (RALSD)...")
    ralsd_val = ralsd(psd_x0, psd_x1, var)
    ralsdnorm_val = ralsd(psdnorm_x0, psdnorm_x1, var)

    # -------------------
    # Temporal PSD
    # -------------------

    # Compute temporal PSD and LSD including normalised version
    click.echo("Computing Temporal Power Spectral Density (PSD) (over time)...")
    tpsd_x0, tpsd_x1 = temporal_psd(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        norm_psd=False,
        nperseg=365,
        weights=xr.DataArray(1.0),
    )
    tpsdnorm_x0, tpsdnorm_x1 = temporal_psd(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        norm_psd=True,
        nperseg=365,
        weights=xr.DataArray(1.0),
    )
    click.echo("Computing Temporal Log Spectral Distance (TLSD) (over time)...")
    tlsd_val = temporal_lsd(tpsd_x0, tpsd_x1, var)
    tlsdnorm_val = temporal_lsd(tpsdnorm_x0, tpsdnorm_x1, var)

    # -------------------
    # pr specific (Bias)
    # -------------------

    if var == "pr":
        # Compute Bias of 98th wet day percentile (over time): field
        click.echo("Computing Bias of 98th wet day percentile (over time): field...")
        biasf_p98wet_ds, targf_p98wet_ds, predf_p98wet_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.season_quantile,
            q=0.98,
            wet_threshold=1.0 * scale + shift,
            output_index=True,
        )

        # Compute Bias of freq ge 1mm/day (over time): field
        # **Precipitation only metric
        click.echo("Computing Bias of freq ge 1mm/day (over time): field...")
        biasf_r1_ds, targf_r1_ds, predf_r1_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_freq_wrt_array,
            threshold=1.0 * scale + shift,
            relation="ge",
            cmean=True,
            output_index=True,
        )

        # Compute Bias of sdii (over time): field
        # **Precipitation only metric
        click.echo("Computing Bias of sdii (over time): field...")
        biasf_sdii_ds, targf_sdii_ds, predf_sdii_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_sdii,
            wet_threshold=1.0 * scale + shift,
            cmean=True,
            output_index=True,
        )

        # Compute Relative Bias of annual max (over time): field
        # **precip Rx1day fast track
        click.echo("Computing Relative Bias of annual max (over time): field...")
        relbiasf_max1day_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            relative=True,
            index_fn=indices.ann_extrema,
            maxmin="max",
            cmean=True,
        )

        # Compute Relative Bias of sdii (over time): field
        # **Precipitation only metric
        click.echo("Computing Relative Bias of sdii (over time): field...")
        relbiasf_sdii_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            relative=True,
            index_fn=indices.ann_sdii,
            wet_threshold=1.0 * scale + shift,
            cmean=True,
        )

        # Compute Relative Bias of 98th wet day percentile (over time): field
        click.echo(
            "Computing Relative Bias of 98th wet day percentile (over time): field..."
        )
        relbiasf_p98wet_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            relative=True,
            index_fn=indices.season_quantile,
            q=0.98,
            wet_threshold=1.0 * scale + shift,
        )

        # Metrics dictionary
        metrics_pr_field = {
            "bias_p98wet_field": biasf_p98wet_ds,
            "bias_r1_field": biasf_r1_ds,
            "bias_sdii_field": biasf_sdii_ds,
            "relbias_p98wet_field": relbiasf_p98wet_ds,
            "relbias_sdii_field": relbiasf_sdii_ds,
            "relbias_rx1day_field": relbiasf_max1day_ds,
            "targ_p98wet_field": targf_p98wet_ds,
            "pred_p98wet_field": predf_p98wet_ds,
            "targ_r1_field": targf_r1_ds,
            "pred_r1_field": predf_r1_ds,
            "targ_sdii_field": targf_sdii_ds,
            "pred_sdii_field": predf_sdii_ds,
        }

    # Compute Bias of daily std (over time): field
    # targ_std_field is also the scale the skill scorecard divides its wedges by
    click.echo("Computing Bias of daily std (over time): field...")
    biasf_std_ds, targf_std_ds, predf_std_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.season_std,
        output_index=True,
    )

    # Save all fast-track metrics
    click.echo(_MSG_COMBINING_SAVING)

    # Metrics dictionaries

    metrics_field = {
        "rmse_field": rmsef_ds,
        "bias_mean_field": biasf_ds,
        "bias_p99_field": biasf_p99_ds,
        "bias_p1_field": biasf_p1_ds,
        "bias_acorr_field": biasf_acorr_ds,
        "bias_std_field": biasf_std_ds,
        "bias_max1day_field": biasf_max1day_ds,
        "bias_min1day_field": biasf_min1day_ds,
        "targ_mean_field": targf_mean_ds,
        "pred_mean_field": predf_mean_ds,
        "targ_p99_field": targf_p99_ds,
        "pred_p99_field": predf_p99_ds,
        "targ_p1_field": targf_p1_ds,
        "pred_p1_field": predf_p1_ds,
        "targ_acorr_field": targf_acorr_ds,
        "pred_acorr_field": predf_acorr_ds,
        "targ_std_field": targf_std_ds,
        "pred_std_field": predf_std_ds,
        "targ_max1day_field": targf_max1day_ds,
        "pred_max1day_field": predf_max1day_ds,
        "targ_min1day_field": targf_min1day_ds,
        "pred_min1day_field": predf_min1day_ds,
    }

    metrics_float = {
        "rmse_float": rmse_ds,
        "ralsd_float": ralsd_val,
        "ralsdnorm_float": ralsdnorm_val,
        "tlsd_float": tlsd_val,
        "tlsdnorm_float": tlsdnorm_val,
    }

    metrics_psd = {
        "psd_x0": psd_x0,
        "psd_x1": psd_x1,
        "psdnorm_x0": psdnorm_x0,
        "psdnorm_x1": psdnorm_x1,
    }

    metrics_tpsd = {
        "tpsd_x0": tpsd_x0,
        "tpsd_x1": tpsd_x1,
        "tpsdnorm_x0": tpsdnorm_x0,
        "tpsdnorm_x1": tpsdnorm_x1,
    }

    # Store metrics to Zarr

    # Computed together, so work the stores share (reading x0/x1, the PSDs
    # behind both the RALSD/TLSD floats and the PSD stores) is done once
    metrics_path_field = _get_output_path(output, "metrics_fast_field.zarr")
    stores: dict[str, dict[str, Any]] = {
        metrics_path_field: metrics_field,
        _get_output_path(output, "metrics_fast_float.zarr"): metrics_float,
    }
    if var == "pr":
        stores[_get_output_path(output, "metrics_fast_pr_field.zarr")] = (
            metrics_pr_field
        )
    stores[_get_output_path(output, "metrics_fast_psd.zarr")] = metrics_psd
    stores[_get_output_path(output, "metrics_fast_tpsd.zarr")] = metrics_tpsd
    write_zarr_many(stores, mode="w", var=var)

    click.echo(f"Saved all fast-track metrics to {metrics_path_field} etc...")

    click.echo("Fast-track evaluation complete.")


@main.command()
@click.option(
    "--x0",
    required=True,
    type=str,
    help=(
        "Path to ground-truth NetCDF file, or a quoted glob pattern "
        "(e.g. 'test/*_century/target/*.nc') to combine several files along time."
    ),
)
@click.option(
    "--x1",
    required=True,
    type=str,
    help=(
        "Path to predictions NetCDF file, or a quoted glob pattern "
        "to combine several files along time."
    ),
)
@click.option(
    "--var",
    required=True,
    type=click.Choice(["pr", "tasmax"]),
    help="Variable to evaluate: precipitation (pr) or maximum daily temperature (tasmax).",
)
@click.option(
    "--output",
    required=True,
    type=str,
    help="Directory, file prefix, or final JSON file path.",
)
@_OPT_SEASON
@click.option(
    "--max-members",
    type=click.IntRange(min=1),
    default=5,
    show_default=True,
    help=(
        "Maximum number of ensemble members (randomly selected) used when the "
        "predictions are an ensemble. Use 1 to evaluate a single random member."
    ),
)
@_OPT_RUNTIME
def benchmark(
    x0: str,
    x1: str,
    var: str,
    output: str,
    season: str | None,
    max_members: int,
    use_dask: bool,
) -> None:
    """Compute scalar CORDEX-ML-Bench comparison metrics for 'pr' or 'tasmax'.

        Parameters
    ----------
    x0 : str
        Path to ground-truth NetCDF file, or a glob pattern matching several
        files, which are combined along time (quote it in the shell).
    x1 : str
        Path to predictions NetCDF file, or a glob pattern matching several
        files, which are combined along time (quote it in the shell).
    var : str
        Variable name to evaluate.
    output : str
        Directory, file prefix, or final Zarr store path.
    season : str | None
        Optional season or month standard name.
    max_members : int
        Maximum number of ensemble members (randomly selected) used when x1 is
        an ensemble. Use 1 to evaluate a single random member.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None

    Notes
    -----
    When x1 is an ensemble, members are handled as in the CORDEX-ML-Bench paper
    and ``cordex-bench-eval``. A random subset of up to ``max_members`` members
    is drawn once (fixed seed ``BENCHMARK_MEMBER_SEED`` for reproducibility) and
    shared by all metrics; one member of that subset is the "single" member.

    - Mean aspects (rmse, bias_mean): ensemble mean of the subset.
    - Extremes (bias_max1day, bias_sdii): index per member, bias averaged over
      members, then absolute value and spatial mean.
    - Distributions (lhd, pss): score per member, averaged over members.
    - ralsd, bias_annstd: single random member.
    """
    _client = _maybe_start_dask(use_dask)

    click.echo(f"Running benchmark evaluation for variable '{var}'...")
    chunks = "auto" if use_dask else None
    click.echo(f"Loading reference: {x0}")
    x0_ds = load_dataset(x0, chunks=chunks)[[var]]
    click.echo(f"Loading prediction: {x1}")
    x1_ds = load_dataset(x1, chunks=chunks)[[var]]

    x1_ds, n_members, members, single_pos = _prepare_benchmark_members(
        x0_ds, x1_ds, max_members
    )

    x0_ds, x1_ds, member_dim = align_dims(x0_ds, x1_ds)
    sdims = spatial_dims(x1_ds, var)

    if var == "pr":
        x0_ds = standardize_precip_units(x0_ds, var)
        x1_ds = standardize_precip_units(x1_ds, var)

    _clip_physical_bounds(x1_ds, (var,))

    # Ensemble mean and single member. The same in deterministic models
    if member_dim is not None:
        x1_ensmean = x1_ds.mean(member_dim, keep_attrs=True)
        x1_single = x1_ds.isel({member_dim: single_pos}, drop=True)
    else:
        x1_ensmean = x1_ds
        x1_single = x1_ds

    def _mean_members(obj):
        """Average over the member dimension, if present."""
        if member_dim is not None and member_dim in obj.dims:
            return obj.mean(member_dim)
        return obj

    scale, shift = convert_threshold_units(x0_ds, var)

    # -------------------
    # RMSE (ensemble mean)
    # -------------------

    click.echo("Computing RMSE of daily data...")
    rmse_ds = rmse_index(
        x0_ds,
        x1_ensmean,
        var=var,
        season=season,
        dim=("time", *sdims),
    )

    # -------------------
    # Bias (ensemble mean)
    # -------------------

    click.echo("Computing bias of the climatology...")
    biasf_ds = bias_index(
        x0_ds,
        x1_ensmean,
        var=var,
        season=season,
        index_fn=indices.mean,
        output_index=False,
    )
    bias_ds = abs(biasf_ds).mean()

    # -------------------
    # RAPSD (single random member)
    # -------------------

    click.echo("Computing Power Spectral Density (PSD)...")
    psd_x0, psd_x1 = psd(
        x0_ds, x1_single, var=var, season=season, fill="mean", method="cordex"
    )
    click.echo("Computing Radially Averaged Log Spectral Distance (RALSD)...")
    ralsd_val = ralsd(psd_x0, psd_x1, var)
    # Alternative (paper): score per member, then mean over members
    #   psd_x0, psd_x1 = psd(x0_ds, x1_ds, var=var, season=season, fill="mean", method="cordex")
    #   ralsd_val = _mean_members(ralsd(psd_x0, psd_x1, var))

    # -------------------
    # Mean annual maxima (index per member, bias averaged over members)
    # -------------------
    click.echo("Computing bias of the mean annual daily maxima...")
    biasf_max1day_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.ann_extrema,
        maxmin="max",
        cmean=True,
    )
    # Aggregate to a scalar
    bias_max1day = abs(_mean_members(biasf_max1day_ds[var])).mean()

    metrics = {
        "rmse": rmse_ds,
        "bias_mean": bias_ds,
        "ralsd": ralsd_val,
        "bias_max1day": bias_max1day,
    }

    # -------------------
    # pr specific
    # -------------------

    if var == "pr":
        click.echo("Computing bias of the Simple Daily Intensity Index (SDII)...")
        biasf_sdii_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_sdii,
            wet_threshold=1.0 * scale + shift,
            cmean=True,
            output_index=False,
        )
        # Aggregate to a scalar
        metrics["bias_sdii"] = abs(_mean_members(biasf_sdii_ds[var])).mean()

        click.echo("Computing Logarithmic Histogram Distance (LHD)...")
        lhd_ds = calc_pdf_metric_xr(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=None,
            dim=("time", *sdims),
            bins_arr=np.linspace(0.0, 600.0, 61),
            typedistance="lhd",
            member_name=member_dim,
        )
        # aggregate to a scalar
        metrics["lhd"] = _mean_members(lhd_ds)

    # -------------------
    # tasmax specific
    # -------------------

    elif var == "tasmax":
        click.echo("Computing the Perkins Skill Score (PSS)...")
        pss_ds = calc_pdf_metric_xr(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=None,
            dim=("time", *sdims),
            bins_arr=None,
            nbins=100,
            bin_target_only=True,
            typedistance="pss",
            member_name=member_dim,
        )
        # aggregate to a scalar
        metrics["pss"] = _mean_members(pss_ds)

        click.echo("Computing bias of the Interannual Variability (IAV)...")
        biasf_annstd_ds = bias_index(
            x0_ds,
            x1_single,
            var=var,
            season=season,
            index_fn=indices.interannual_var,
        )
        # Aggregate to a scalar
        metrics["bias_annstd"] = abs(biasf_annstd_ds).mean()
        # Alternative (paper):
        #   biasf_annstd_ds = bias_index(
        #       x0_ds,
        #       x1_ds,
        #       var=var,
        #       season=season,
        #       index_fn=indices.interannual_var,
        #   )
        #   metrics["bias_annstd"] = abs(_mean_members(biasf_annstd_ds)).mean()

    # Save all benchmark-track metrics
    click.echo(_MSG_COMBINING_SAVING)

    metrics = dict(sorted(metrics.items()))
    metrics_path = _get_output_path(output, "metrics_benchmark.json")
    write_json(
        metrics,
        metrics_path,
        var=var,
        attrs={"n_members": n_members, "members": members},
    )

    click.echo(f"Saved benchmark metrics to {metrics_path}")

    click.echo("Benchmark evaluation complete.")


@main.command()
@click.option(
    "--hist",
    required=True,
    type=click.Path(exists=True),
    help="Historical-period NetCDF for one source (RCM-truth or a model).",
)
@click.option(
    "--fut",
    required=True,
    type=click.Path(exists=True),
    help="Future-period NetCDF for the same source.",
)
@_OPT_VAR
@_OPT_OUTPUT_ZARR
@click.option(
    "--season",
    type=str,
    default=None,
    help="Optional season/month to filter for the field/series/float metrics "
    "(the month store always spans all 12 months).",
)
@_OPT_MEMBER_NUM
@_OPT_RUNTIME
def signal(
    hist: str,
    fut: str,
    var: str,
    output: str,
    season: str | None,
    member_num: int | None,
    use_dask: bool,
) -> None:
    """
    Run the climate-change-signal workflow for one source.

    Computes the change of each climatological index between the historical and
    future periods (future - historical) for a single source -- the RCM-truth or
    one model. The command is source-agnostic and never needs the ground truth:
    the signal *bias* (model vs. RCM-truth) is obtained downstream by comparing
    two of these bundles (e.g. in the signal scorecard). The index set is
    mean/P01/P99 for non-precip variables and R01/SDII/RX1day for precip; each is
    stored as an absolute ``delta`` and a relative ``reldelta``.

    Writes four Zarr bundles, each stacked along a ``diagnostic`` dimension:
    ``metrics_signal_field`` (lat, lon), ``metrics_signal_series`` (year),
    ``metrics_signal_month`` (month), and ``metrics_signal_float`` (scalars).

    Parameters
    ----------
    hist, fut : str
        Historical and future NetCDF files for the same source.
    var : str
        Variable name to evaluate.
    output : str
        Directory, file prefix, or final Zarr store path.
    season : str | None
        Optional season/month for the field/series/float metrics.
    member_num : int | None
        Option to evaluate a single member or the ensemble mean of the source.
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        None (default) also collapses any member dimension to the ensemble mean.
        Ignored (with a warning) if the data has no member dimension.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    _client = _maybe_start_dask(use_dask)

    click.echo(f"Running climate-change-signal workflow for variable '{var}'...")
    chunks = "auto" if use_dask else None
    click.echo(f"Loading hist: {hist}")
    hist_ds = canonicalize_units(load_dataset(hist, chunks=chunks)[[var]], var)
    click.echo(f"Loading fut: {fut}")
    fut_ds = canonicalize_units(load_dataset(fut, chunks=chunks)[[var]], var)
    # Optionally reduce a member dimension (select one member); member == -1 or
    # None fall through to the ensemble mean taken inside compute_signal.
    hist_ds = _select_member(hist_ds, var, member_num)
    fut_ds = _select_member(fut_ds, var, member_num)
    # Snap the future grid to the historical one so field arithmetic lines up.
    fut_ds = snap_grid(hist_ds, fut_ds)

    _clip_physical_bounds(hist_ds, (var,), label="hist")
    _clip_physical_bounds(fut_ds, (var,), label="fut")

    # Thresholds follow the (now canonical) data units.
    scale, shift = convert_threshold_units(hist_ds, var)

    click.echo("Computing delta and reldelta per index...")
    field, series, month, flt = compute_signal(
        hist_ds,
        fut_ds,
        var=var,
        scale=scale,
        shift=shift,
        season=season,
    )

    click.echo(_MSG_COMBINING_SAVING)
    field_path = _get_output_path(output, "metrics_signal_field.zarr")
    # Computed together, so the hist/fut reads they share are done once
    write_zarr_many(
        {
            field_path: field,
            _get_output_path(output, "metrics_signal_series.zarr"): series,
            _get_output_path(output, "metrics_signal_month.zarr"): month,
            _get_output_path(output, "metrics_signal_float.zarr"): flt,
        },
        mode="w",
        var=var,
    )

    click.echo(f"Saved all signal metrics to {field_path} etc...")
    click.echo("Climate-change-signal workflow complete.")


@main.command()
@_OPT_STANDARD_PAIR
def slow(
    x0: str,
    x1: str,
    var: str,
    output: str,
    season: str | None,
    member_num: int | None,
    use_dask: bool,
) -> None:
    """
    Run the slow-track evaluation workflow.

    Computes Distribution scores, Bias of various indices,
    and correlation metrics for x1 wrt x0
    for the specified variable and optionally filters by season.

    Parameters
    ----------
    x0 : str
        Path to ground-truth NetCDF file.
    x1 : str
        Path to predictions NetCDF file.
    var : str
        Variable name to evaluate.
    output : str
        Directory, file prefix, or final Zarr store path.
    season : str | None
        Optional season or month standard name.
    member_num : int | None
        Option to evaluate a single member or the ensemble mean.
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        Ignored (with a warning) if x1 has no member dimension.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    _client = _maybe_start_dask(use_dask)

    click.echo(f"Running slow-track evaluation for variable '{var}'...")
    x0_ds, x1_ds, member_dim, sdims, scale, shift = _load_and_prepare_univariate_pair(
        x0, x1, var, member_num, use_dask
    )

    # -------------------
    # Bias
    # -------------------

    # Compute Bias of std of annual means (over time): field
    click.echo("Computing Bias of std of annual means (over time): field...")
    biasf_annstd_ds, targf_annstd_ds, predf_annstd_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.interannual_var,
        output_index=True,
    )

    # Compute Bias of 90th percentile (over time): field
    click.echo("Computing Bias of 90th percentile (over time): field...")
    biasf_p90_ds, targf_p90_ds, predf_p90_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.season_quantile,
        q=0.90,
        output_index=True,
    )

    # -------------------
    # Distribution scores per grid point
    # -------------------

    # Compute Wasserstein Distance (over time): field
    click.echo("Computing Wasserstein Distance (over time): field...")
    wdf_ds = calc_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=None,
        dim=("time",),
        typedistance="wd",
        member_name=member_dim,
    )

    # Compute Wasserstein Distance hist method (over time): field
    click.echo("Computing Wasserstein Distance hist method (over time): field...")
    wdhf_ds = calc_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=None,
        dim=("time",),
        bins_arr=None,
        nbins=100,
        bin_target_only=True,
        typedistance="wdh",
        member_name=member_dim,
    )

    # Compute FCSS (over time): field
    click.echo("Computing FCSS (over time): field...")
    fcssf_ds = calc_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=None,
        dim=("time",),
        bins_arr=None,
        nbins=100,
        bin_target_only=True,
        typedistance="fcss",
        member_name=member_dim,
    )

    # Compute PSS (over time): field
    click.echo("Computing PSS (over time): field...")
    pssf_ds = calc_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=None,
        dim=("time",),
        bins_arr=None,
        nbins=100,
        bin_target_only=True,
        typedistance="pss",
        member_name=member_dim,
    )

    # Compute LHD (over time): field
    click.echo("Computing LHD (over time): field...")
    lhdf_ds = calc_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=None,
        dim=("time",),
        bins_arr=None,
        nbins=100,
        bin_target_only=True,
        typedistance="lhd",
        member_name=member_dim,
    )

    # -------------------
    # Distribution scores for flattened data
    # -------------------

    # Compute Wasserstein Distance hist method (over time, lat, lon): float
    click.echo(
        "Computing Wasserstein Distance hist method (over time, lat, lon): float..."
    )
    wdh_ds = calc_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=None,
        dim=("time", *sdims),
        bins_arr=None,
        nbins=100,
        bin_target_only=True,
        typedistance="wdh",
        member_name=member_dim,
    )

    # Compute FCSS (over time, lat, lon): float
    click.echo("Computing FCSS (over time, lat, lon): float...")
    fcss_ds = calc_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=None,
        dim=("time", *sdims),
        bins_arr=None,
        nbins=100,
        bin_target_only=True,
        typedistance="fcss",
        member_name=member_dim,
    )

    # Compute PSS (over time, lat, lon): float
    click.echo("Computing PSS (over time, lat, lon): float...")
    pss_ds = calc_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=None,
        dim=("time", *sdims),
        bins_arr=None,
        nbins=100,
        bin_target_only=True,
        typedistance="pss",
        member_name=member_dim,
    )

    # Compute LHD (over time, lat, lon): float
    click.echo("Computing LHD (over time, lat, lon): float...")
    lhd_ds = calc_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=None,
        dim=("time", *sdims),
        bins_arr=None,
        nbins=100,
        bin_target_only=True,
        typedistance="lhd",
        member_name=member_dim,
    )

    # Compute histogram (over flattened dims): series
    click.echo("Computing histogram (over flattened dims): series...")
    targ_hist_ds, pred_hist_ds, bins_hist_ds = calc_histdata_xr(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=None,
        bins_arr=None,
        nbins=100,
        bin_target_only=True,
    )

    # -------------------
    # Temporal Correlation
    # -------------------

    # Compute Pearson Correlation of daily data (over time): field
    click.echo("Computing Pearson Correlation of daily data (over time): field...")
    pcorrf_ds = corr_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        dim=("time"),
    )

    # Compute Spearman's Correlation of daily data (over time): field
    click.echo("Computing Spearman's Correlation of daily data (over time): field...")
    scorrf_ds = corr_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        dim=("time"),
        srank=True,
    )

    # -------------------
    # Temporal Coherence
    # -------------------

    # Compute temporal coherence
    click.echo("Computing Temporal Coherence (over time)...")
    temp_coh = temporal_coherence(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        nperseg=365,
        aggregate=True,
        weights=xr.DataArray(1.0),
    )

    # -------------------
    # Spatial pattern metrics per timestep
    # -------------------

    # Compute RMSE of daily data (over lat, lon): series
    click.echo("Computing RMSE of daily data (over lat, lon): series...")
    rmses_ds = rmse_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        dim=sdims,
    )

    # Compute Pearson Correlation of daily data (over lat, lon): series
    click.echo("Computing Pearson Correlation of daily data (over lat, lon): series...")
    pcorrs_ds = corr_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        dim=sdims,
    )

    # Compute Spearman Correlation of daily data (over lat, lon): series
    click.echo(
        "Computing Spearman Correlation of daily data (over lat, lon): series..."
    )
    scorrs_ds = corr_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        dim=sdims,
        srank=True,
    )

    if var == "pr":
        # -------------------
        # Bias
        # -------------------

        # Compute Bias of 90th wet day percentile (over time): field
        click.echo("Computing Bias of 90th wet day percentile (over time): field...")
        biasf_p90wet_ds, targf_p90wet_ds, predf_p90wet_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.season_quantile,
            q=0.9,
            wet_threshold=1.0 * scale + shift,
            output_index=True,
        )

        # Compute Bias of 95th wet day percentile (over time): field
        click.echo("Computing Bias of 95th wet day percentile (over time): field...")
        biasf_p95wet_ds, targf_p95wet_ds, predf_p95wet_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.season_quantile,
            q=0.95,
            wet_threshold=1.0 * scale + shift,
            output_index=True,
        )

        # Compute Bias of 99th wet day percentile (over time): field
        click.echo("Computing Bias of 99th wet day percentile (over time): field...")
        biasf_p99wet_ds, targf_p99wet_ds, predf_p99wet_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.season_quantile,
            q=0.99,
            wet_threshold=1.0 * scale + shift,
            output_index=True,
        )

        # Compute Bias of R95P (over time): field
        click.echo("Computing Bias of R95P (over time): field...")
        click.echo(
            "Assumes already computed target and prediction percentiles above..."
        )
        biasf_r95p_ds, targf_r95p_ds, predf_r95p_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_sum_wrt_array,
            cmean=True,
            output_index=True,
            x0_index_kwargs={"threshold": targf_p95wet_ds},
            x1_index_kwargs={"threshold": targf_p95wet_ds},
        )

        # Compute Bias of R99P (over time): field
        click.echo("Computing Bias of R99P (over time): field...")
        click.echo(
            "Assumes already computed target and prediction percentiles above..."
        )
        biasf_r99p_ds, targf_r99p_ds, predf_r99p_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_sum_wrt_array,
            cmean=True,
            output_index=True,
            x0_index_kwargs={"threshold": targf_p99wet_ds},
            x1_index_kwargs={"threshold": targf_p99wet_ds},
        )

        # Compute Bias of annual 5 day max (over time): field
        click.echo("Computing Bias of annual 5 day max (over time): field...")
        biasf_max5day_ds, targf_max5day_ds, predf_max5day_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_max_nday,
            ndays=5,
            stat="sum",
            cmean=True,
            output_index=True,
        )

        # Compute Bias of freq ge 10mm/day (over time): field
        # **Precipitation only metric
        click.echo("Computing Bias of freq ge 10mm/day (over time): field...")
        biasf_r10_ds, targf_r10_ds, predf_r10_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_freq_wrt_array,
            threshold=10.0 * scale + shift,
            relation="ge",
            cmean=True,
            output_index=True,
        )

        # Compute Bias of freq ge 20mm/day (over time): field
        # **Precipitation only metric
        click.echo("Computing Bias of freq ge 20mm/day (over time): field...")
        biasf_r20_ds, targf_r20_ds, predf_r20_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_freq_wrt_array,
            threshold=20.0 * scale + shift,
            relation="ge",
            cmean=True,
            output_index=True,
        )

        # Compute Bias of max dry spell length (over time): field
        click.echo("Computing Bias of max dry spell length (over time): field...")
        biasf_cdd_ds, targf_cdd_ds, predf_cdd_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_maxspell_wrt_array,
            threshold=1.0 * scale + shift,
            relation="lt",
            cmean=True,
            output_index=True,
        )

        # Compute Bias of max wet spell length (over time): field
        click.echo("Computing Bias of max wet spell length (over time): field...")
        biasf_cwd_ds, targf_cwd_ds, predf_cwd_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_maxspell_wrt_array,
            threshold=1.0 * scale + shift,
            relation="ge",
            cmean=True,
            output_index=True,
        )

        # Compute Relative Bias of 90th wet day percentile (over time): field
        click.echo(
            "Computing Relative Bias of 90th wet day percentile (over time): field..."
        )
        relbiasf_p90wet_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            relative=True,
            index_fn=indices.season_quantile,
            q=0.9,
            wet_threshold=1.0 * scale + shift,
        )

        # Compute Relative Bias of R95P (over time): field
        click.echo("Computing Relative Bias of R95P (over time): field...")
        relbiasf_r95p_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            relative=True,
            index_fn=indices.ann_sum_wrt_array,
            cmean=True,
            output_index=False,
            x0_index_kwargs={"threshold": targf_p95wet_ds},
            x1_index_kwargs={"threshold": targf_p95wet_ds},
        )

        # Compute Relative Bias of R99P (over time): field
        click.echo("Computing Relative Bias of R99P (over time): field...")
        relbiasf_r99p_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            relative=True,
            index_fn=indices.ann_sum_wrt_array,
            cmean=True,
            output_index=False,
            x0_index_kwargs={"threshold": targf_p99wet_ds},
            x1_index_kwargs={"threshold": targf_p99wet_ds},
        )

        # Compute Relative Bias of annual 5 day max (over time): field
        click.echo("Computing Relative Bias of annual 5 day max (over time): field...")
        relbiasf_max5day_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            relative=True,
            index_fn=indices.ann_max_nday,
            ndays=5,
            stat="sum",
            cmean=True,
            output_index=False,
        )

        metrics_pr_field = {
            "bias_p90wet_field": biasf_p90wet_ds,
            "bias_p95wet_field": biasf_p95wet_ds,
            "bias_p99wet_field": biasf_p99wet_ds,
            "bias_r95p_field": biasf_r95p_ds,
            "bias_r99p_field": biasf_r99p_ds,
            "bias_max5day_field": biasf_max5day_ds,
            "bias_r10_field": biasf_r10_ds,
            "bias_r20_field": biasf_r20_ds,
            "bias_cdd_field": biasf_cdd_ds,
            "bias_cwd_field": biasf_cwd_ds,
            "relbias_p90wet_field": relbiasf_p90wet_ds,
            "relbias_r95p_field": relbiasf_r95p_ds,
            "relbias_r99p_field": relbiasf_r99p_ds,
            "relbias_max5day_field": relbiasf_max5day_ds,
            "targ_p90wet_field": targf_p90wet_ds,
            "pred_p90wet_field": predf_p90wet_ds,
            "targ_p95wet_field": targf_p95wet_ds,
            "pred_p95wet_field": predf_p95wet_ds,
            "targ_p99wet_field": targf_p99wet_ds,
            "pred_p99wet_field": predf_p99wet_ds,
            "targ_r95p_field": targf_r95p_ds,
            "pred_r95p_field": predf_r95p_ds,
            "targ_r99p_field": targf_r99p_ds,
            "pred_r99p_field": predf_r99p_ds,
            "targ_max5day_field": targf_max5day_ds,
            "pred_max5day_field": predf_max5day_ds,
            "targ_r10_field": targf_r10_ds,
            "pred_r10_field": predf_r10_ds,
            "targ_r20_field": targf_r20_ds,
            "pred_r20_field": predf_r20_ds,
            "targ_cdd_field": targf_cdd_ds,
            "pred_cdd_field": predf_cdd_ds,
            "targ_cwd_field": targf_cwd_ds,
            "pred_cwd_field": predf_cwd_ds,
        }

    if var == "tasmax":
        # -------------------
        # Bias
        # -------------------

        # Compute Bias of freq ge 25C (over time): field
        # **Tasmax only metric Summer Days
        click.echo("Computing  Bias of freq ge 25C (over time): field...")
        biasf_su_ds, targf_su_ds, predf_su_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_freq_wrt_array,
            threshold=25.0 * scale + shift,
            relation="ge",
            cmean=True,
            output_index=True,
        )

        # Compute Bias of freq ge 35C (over time): field
        # **Tasmax only metric Hot Days
        click.echo("Computing  Bias of freq ge 35C (over time): field...")
        biasf_hot_ds, targf_hot_ds, predf_hot_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_freq_wrt_array,
            threshold=35.0 * scale + shift,
            relation="ge",
            cmean=True,
            output_index=True,
        )

        # Compute Bias of freq lt 0C (over time): field
        # **Tasmax only metric Ice Days
        click.echo("Computing  Bias of freq lt 0C (over time): field...")
        biasf_ice_ds, targf_ice_ds, predf_ice_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_freq_wrt_array,
            threshold=0.0 * scale + shift,
            relation="lt",
            cmean=True,
            output_index=True,
        )

        metrics_tasmax = {
            "bias_su_field": biasf_su_ds,
            "bias_hot_field": biasf_hot_ds,
            "bias_ice_field": biasf_ice_ds,
            "targ_su_field": targf_su_ds,
            "pred_su_field": predf_su_ds,
            "targ_hot_field": targf_hot_ds,
            "pred_hot_field": predf_hot_ds,
            "targ_ice_field": targf_ice_ds,
            "pred_ice_field": predf_ice_ds,
        }

    if var == "tasmin":
        # -------------------
        # Bias
        # -------------------

        # Compute Bias of freq ge 20C (over time): field
        # **Tasmin only metric Tropical Nights
        click.echo("Computing  Bias of freq ge 20C (over time): field...")
        biasf_trop_ds, targf_trop_ds, predf_trop_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_freq_wrt_array,
            threshold=20.0 * scale + shift,
            relation="ge",
            cmean=True,
            output_index=True,
        )

        # Compute Bias of freq lt 0C (over time): field
        # **Tasmin only metric Frost Days
        click.echo("Computing  Bias of freq lt 0C (over time): field...")
        biasf_frost_ds, targf_frost_ds, predf_frost_ds = bias_index(
            x0_ds,
            x1_ds,
            var=var,
            season=season,
            index_fn=indices.ann_freq_wrt_array,
            threshold=0.0 * scale + shift,
            relation="lt",
            cmean=True,
            output_index=True,
        )

        metrics_tasmin = {
            "bias_tropnight_field": biasf_trop_ds,
            "bias_frost_field": biasf_frost_ds,
            "targ_tropnight_field": targf_trop_ds,
            "pred_tropnight_field": predf_trop_ds,
            "targ_frost_field": targf_frost_ds,
            "pred_frost_field": predf_frost_ds,
        }

    # Consolidate and save all slow metrics
    click.echo(_MSG_COMBINING_SAVING)
    metrics = {
        "bias_annstd_field": biasf_annstd_ds,
        "bias_p90_field": biasf_p90_ds,
        "wd_field": wdf_ds,
        "wdh_field": wdhf_ds,
        "fcss_field": fcssf_ds,
        "pss_field": pssf_ds,
        "lhd_field": lhdf_ds,
        "pcorr_field": pcorrf_ds,
        "scorr_field": scorrf_ds,
        "targ_annstd_field": targf_annstd_ds,
        "pred_annstd_field": predf_annstd_ds,
        "targ_p90_field": targf_p90_ds,
        "pred_p90_field": predf_p90_ds,
    }

    metrics_hist = {
        "targ_hist_series": targ_hist_ds,
        "pred_hist_series": pred_hist_ds,
        "bins_hist_series": bins_hist_ds,
        "wdh_float": wdh_ds,
        "fcss_float": fcss_ds,
        "pss_float": pss_ds,
        "lhd_float": lhd_ds,
    }

    metrics_series = {
        "rmse_series": rmses_ds,
        "pcorr_series": pcorrs_ds,
        "scorr_series": scorrs_ds,
    }

    metrics_tcoh = {
        "tcoh_series": temp_coh,
    }

    # Computed together, so the x0/x1 reads the stores share are done once
    metrics_path_field = _get_output_path(output, "metrics_slow_field.zarr")
    stores: dict[str, dict[str, Any]] = {
        metrics_path_field: metrics,
        _get_output_path(output, "metrics_slow_series.zarr"): metrics_series,
        _get_output_path(output, "metrics_slow_tcoh.zarr"): metrics_tcoh,
    }
    if var == "pr":
        stores[_get_output_path(output, "metrics_slow_pr_field.zarr")] = (
            metrics_pr_field
        )
    if var == "tasmax":
        stores[_get_output_path(output, "metrics_slow_tasmax_field.zarr")] = (
            metrics_tasmax
        )
    if var == "tasmin":
        stores[_get_output_path(output, "metrics_slow_tasmin_field.zarr")] = (
            metrics_tasmin
        )
    stores[_get_output_path(output, "metrics_slow_hist.zarr")] = metrics_hist
    write_zarr_many(stores, mode="w", var=var)

    click.echo(f"Saved all slow-track metrics to {metrics_path_field} etc...")

    click.echo("Slow-track evaluation complete.")


@main.command()
@_OPT_X0
@_OPT_X1
@click.option(
    "--x0-var2",
    type=click.Path(exists=True),
    default=None,
    help="Optional path to ground-truth NetCDF file for var2, "
    "if var2 is not in the x0 file.",
)
@click.option(
    "--x1-var2",
    type=click.Path(exists=True),
    default=None,
    help="Optional path to predictions NetCDF file for var2, "
    "if var2 is not in the x1 file.",
)
@_OPT_VAR
@click.option("--var2", required=True, type=str, help="2nd Variable name to evaluate.")
@_OPT_OUTPUT_ZARR
@_OPT_SEASON
@_OPT_MEMBER_NUM
@_OPT_RUNTIME
def multivar(
    x0: str,
    x1: str,
    x0_var2: str | None,
    x1_var2: str | None,
    var: str,
    var2: str,
    output: str,
    season: str | None,
    member_num: int | None,
    use_dask: bool,
) -> None:
    """
    Run the multi-variate evaluation workflow.

    Computes Pearson and Spearman Correlation between two variables
    for reference and prediction datasets, along with their biases.

    Parameters
    ----------
    x0 : str
        Path to ground-truth NetCDF file.
    x1 : str
        Path to predictions NetCDF file.
    x0_var2 : str | None
        Optional path to ground-truth NetCDF file containing var2. If None,
        var2 is read from x0.
    x1_var2 : str | None
        Optional path to predictions NetCDF file containing var2. If None,
        var2 is read from x1.
    var : str
        Variable name to evaluate.
    var2 : str
        2nd Variable name to evaluate.
    output : str
        Directory, file prefix, or final Zarr store path.
    season : str | None
        Optional season or month standard name.
    member_num : int | None
        Option to evaluate a single member or the ensemble mean.
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        Ignored (with a warning) if x1 has no member dimension.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    _client = _maybe_start_dask(use_dask)

    click.echo(f"Running multi-variate evaluation for variables '{var}', '{var2}'...")
    chunks = "auto" if use_dask else None
    click.echo(f"Loading reference: {x0}")
    x0_ds = load_dataset(x0, chunks=chunks)
    click.echo(f"Loading prediction: {x1}")
    x1_ds = load_dataset(x1, chunks=chunks)

    if x0_var2 is not None:
        click.echo(f"Loading reference for {var2}: {x0_var2}")
        x0_ds = _merge_var2(x0_ds, x0_var2, var, var2, use_dask)
    if x1_var2 is not None:
        click.echo(f"Loading prediction for {var2}: {x1_var2}")
        x1_ds = _merge_var2(x1_ds, x1_var2, var, var2, use_dask)

    x0_ds = x0_ds[[var, var2]]
    x1_ds = x1_ds[[var, var2]]

    _clip_physical_bounds(x1_ds, (var, var2))

    x0_ds, x1_ds, member_dim = align_dims(x0_ds, x1_ds, member=member_num)
    _harmonize_pr_units(x0_ds, x1_ds, (var, var2))
    sdims = spatial_dims(x1_ds, var)

    scale, shift = convert_threshold_units(x0_ds, var)

    # Compute bivariate distribution scores

    pss_ds = calc_bivariate_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var_x=var,
        var_y=var2,
        index_fn=None,
        dim=("time", *sdims),
        season=season,
        nbins=50,
        bin_target_only=True,
        typedistance="pss",
        member_name=member_dim,
    )

    lhd_ds = calc_bivariate_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var_x=var,
        var_y=var2,
        index_fn=None,
        dim=("time", *sdims),
        season=season,
        nbins=50,
        bin_target_only=True,
        typedistance="lhd",
        member_name=member_dim,
    )

    pssf_ds = calc_bivariate_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var_x=var,
        var_y=var2,
        index_fn=None,
        dim=("time",),
        season=season,
        nbins=50,
        bin_target_only=True,
        typedistance="pss",
        member_name=member_dim,
    )

    lhdf_ds = calc_bivariate_pdf_metric_xr(
        x0_ds,
        x1_ds,
        var_x=var,
        var_y=var2,
        index_fn=None,
        dim=("time",),
        season=season,
        nbins=50,
        bin_target_only=True,
        typedistance="lhd",
        member_name=member_dim,
    )

    # Compute Pearson Correlation of daily data between variables (over time): field
    click.echo(
        "Computing Pearson Correlation of daily data between variables (over time): field..."
    )
    targ_mv_pcorrf_ds, pred_mv_pcorrf_ds, bias_mv_pcorrf_ds = (
        bias_multivariable_correlation(
            x0_ds,
            x1_ds,
            var_x=var,
            var_y=var2,
            season=season,
        )
    )

    # Compute Spearman's rank correlation between variables (over time): field
    click.echo(
        "Computing Spearman's Correlation of daily data between variables (over time): field..."
    )
    targ_mv_scorrf_ds, pred_mv_scorrf_ds, bias_mv_scorrf_ds = (
        bias_multivariable_correlation(
            x0_ds,
            x1_ds,
            var_x=var,
            var_y=var2,
            season=season,
            srank=True,
        )
    )

    if {var, var2} == {"tasmax", "tasmin"}:
        # Difference between the two reference variables (var - var2)
        diff_name = "tasmax_tasmin"
        x0_diff = (x0_ds["tasmax"] - x0_ds["tasmin"]).to_dataset(name=diff_name)
        x0_diff[diff_name].attrs["long_name"] = "tasmax minus tasmin"
        x1_diff = (x1_ds["tasmax"] - x1_ds["tasmin"]).to_dataset(name=diff_name)
        x1_diff[diff_name].attrs["long_name"] = "tasmax minus tasmin"
        # Compute bias of annual max diurnal temperature range
        # Compute Bias of annual max (over time): field
        # **precip Rx1day fast track; temperature TXx, TNx slow track?
        click.echo("Computing Bias of annual max (over time): field...")
        biasf_maxdtr_ds, targf_maxdtr_ds, predf_maxdtr_ds = bias_index(
            x0_diff,
            x1_diff,
            var=diff_name,
            season=season,
            index_fn=indices.ann_extrema,
            maxmin="max",
            cmean=True,
            output_index=True,
        )

    # Consolidate and save all slow metrics
    click.echo(_MSG_COMBINING_SAVING)
    metrics = {
        "targ_mv_pcorr_field": targ_mv_pcorrf_ds,
        "pred_mv_pcorr_field": pred_mv_pcorrf_ds,
        "bias_mv_pcorr_field": bias_mv_pcorrf_ds,
        "targ_mv_scorr_field": targ_mv_scorrf_ds,
        "pred_mv_scorr_field": pred_mv_scorrf_ds,
        "bias_mv_scorr_field": bias_mv_scorrf_ds,
        "pss_field": pssf_ds,
        "lhd_field": lhdf_ds,
    }

    metrics_float = {
        "pss_float": pss_ds,
        "lhd_float": lhd_ds,
    }

    # Computed together, so the x0/x1 reads the stores share are done once
    metrics_path = _get_output_path(output, "metrics_mv_field.zarr")
    stores: dict[str, dict[str, Any]] = {
        metrics_path: metrics,
        _get_output_path(output, "metrics_mv_float.zarr"): metrics_float,
    }
    if {var, var2} == {"tasmax", "tasmin"}:
        stores[_get_output_path(output, "metrics_dtr_field.zarr")] = {
            "targ_maxdtr_field": targf_maxdtr_ds,
            "pred_maxdtr_field": predf_maxdtr_ds,
            "bias_maxdtr_field": biasf_maxdtr_ds,
        }
    write_zarr_many(stores, mode="w", var=f"{var}_{var2}")

    click.echo(f"Saved all multi-variate metrics to {metrics_path} etc...")

    click.echo("Multi-variate evaluation complete.")


def _parse_n_members(spec: str | None) -> list[int] | None:
    """Parse the ``--n-members`` spec into an ordered list of sub-ensemble sizes.

    ``None`` (the option omitted) means "score the ensemble as it comes" and is
    returned as None, which keeps the output identical to a run of this command
    from before the option existed. Otherwise the spec is a comma-separated list
    of positive sizes, e.g. ``"2,4,6,8,10"``; a single ``"4"`` is just a
    one-element sweep.

    Parameters
    ----------
    spec : str | None
        The raw option value.

    Returns
    -------
    list[int] | None
        Sizes in the given order, duplicates removed, or None.

    Raises
    ------
    click.BadParameter
        If an entry is not a positive integer.
    """
    if spec is None:
        return None
    sizes: list[int] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            n = int(token)
        except ValueError:
            raise click.BadParameter(
                f"{token!r} is not an integer", param_hint="--n-members"
            )
        if n < 1:
            raise click.BadParameter(
                f"{n} is not a positive size", param_hint="--n-members"
            )
        if n not in sizes:
            sizes.append(n)
    if not sizes:
        raise click.BadParameter("no sizes given", param_hint="--n-members")
    return sizes


def _prob_metrics(x0_ds, x1_ds, var: str, season: str | None, sdims, nmem: int):
    """The probabilistic diagnostics of ONE (sub-)ensemble.

    Factored out of :func:`prob` so the command can score several ensemble sizes
    from a single load of the prediction file.

    Parameters
    ----------
    x0_ds, x1_ds : xr.Dataset
        Reference and (possibly member-subset) prediction, already aligned.
    var : str
        Variable being scored.
    season : str | None
        Optional season/month filter.
    sdims : tuple[str, ...]
        Spatial dimensions to average over for the domain scalars.
    nmem : int
        Number of members in ``x1_ds``. Below 2 the spread-error statistics are
        undefined and simply absent from the returned bundles.

    Returns
    -------
    tuple[dict, dict]
        The ``(field, float)`` diagnostic bundles, keyed as they are stored.
    """
    # -------------------
    # CRPS
    # -------------------

    # Compute mean crps (over time): field
    click.echo("Computing mean crps (over time): field...")
    crpsf_ds = crps_xr(
        x0_ds,
        x1_ds,
        var=var,
        dim=("time"),
        season=season,
        fair_est=True,
    )

    # Compute mean crps (over time, lat, lon): float
    click.echo("Computing mean crps (over time, lat, lon): float...")
    crps_ds = crpsf_ds.mean(dim=sdims)

    # -------------------
    # Brier Score
    # -------------------

    # Compute mean brier score wrt p50 (over time): field
    click.echo("Computing mean brier score wrt p50 (over time): field...")
    targ_p50 = indices.season_quantile(x0_ds, var, q=0.5, season=season)
    bs50pf_ds = bs_xr(
        x0_ds,
        x1_ds,
        var=var,
        threshold=targ_p50,
        relation="gt",
        dim=("time"),
        season=season,
        fair_est=True,
    )

    # Compute mean brier score wrt p50 (over time, lat, lon): float
    click.echo("Computing mean brier score wrt p50 (over time, lat, lon): float...")
    bs50p_ds = bs50pf_ds.mean(dim=sdims)

    metrics_field: dict[str, xr.Dataset | xr.DataArray] = {
        "crps_mean_field": crpsf_ds,
        "bs50p_field": bs50pf_ds,
    }
    metrics_float: dict[str, xr.Dataset | xr.DataArray] = {
        "crps_mean_float": crps_ds,
        "bs50p_float": bs50p_ds,
    }

    # -------------------
    # Spread-Error statistics
    # -------------------

    if nmem > 1:
        # Compute spread-error ratio (over time): field
        click.echo("Computing spread-error ratio (over time): field...")
        metrics_field["se_ssrat_field"] = mean_spread_skill_ratio(
            x0_ds,
            x1_ds,
            var=var,
            dim=("time"),
            season=season,
        )
        # Compute spread-error ratio (over time, lat, lon): float
        click.echo("Computing spread-error ratio (over time, lat, lon): float...")
        metrics_float["se_ssrat_float"] = mean_spread_skill_ratio(
            x0_ds,
            x1_ds,
            var=var,
            dim=("time", *sdims),
            season=season,
        )

    else:
        click.echo(
            "WARNING: No. members < 2 so can't compute spread-error stats, "
            "CRPS reduces to MAE, and Brier Score reduces to 0/1 "
            "(indicator) loss."
        )

    return metrics_field, metrics_float


def _stack_over_n_members(bundles: list[dict], sizes: list[int]) -> dict:
    """Stack per-ensemble-size diagnostic bundles along an ``n_members`` dim.

    ``bundles[i]`` holds the diagnostics scored on ``sizes[i]`` members. The
    result keys the same diagnostics, each concatenated along a new
    ``n_members`` dimension whose coordinate is the ensemble size -- so one
    store carries the whole sweep and a reader selects the size it wants.

    A diagnostic missing from any single bundle (the spread-error statistics on
    a 1-member sub-ensemble) is dropped with a warning, so the stacked
    diagnostics stay rectangular.

    Parameters
    ----------
    bundles : list[dict]
        One diagnostic bundle per ensemble size, in the order of ``sizes``.
    sizes : list[int]
        The ensemble sizes actually scored.

    Returns
    -------
    dict
        The stacked bundle, ready for :func:`write_zarr`.
    """
    common = [k for k in bundles[0] if all(k in b for b in bundles)]
    for key in bundles[0]:
        if key not in common:
            click.echo(f"WARNING: {key} not available for every size; dropped")
    stacked = {}
    for key in common:
        da = xr.concat([b[key] for b in bundles], dim="n_members")
        stacked[key] = da.assign_coords(n_members=sizes)
    return stacked


@main.command()
@_OPT_X0
@_OPT_X1
@_OPT_VAR
@_OPT_OUTPUT_ZARR
@_OPT_SEASON
@click.option(
    "--n-members",
    type=str,
    default=None,
    help="Comma-separated sub-ensemble sizes to score (e.g. '2,4,6,8,10'); the "
    "results are stacked along an 'n_members' dimension. Default: the whole "
    "ensemble, with no such dimension.",
)
@_OPT_RUNTIME
def prob(
    x0: str,
    x1: str,
    var: str,
    output: str,
    season: str | None,
    n_members: str | None,
    use_dask: bool,
) -> None:
    """
    Run probabilistic evaluation workflow.

    Computes CRPS, Brier Score and Spread-Error ratio between x0 and x1
    for the specified variable and optionally filters by season.

    Parameters
    ----------
    x0 : str
        Path to ground-truth NetCDF file.
    x1 : str
        Path to predictions NetCDF file.
    var : str
        Variable name to evaluate.
    output : str
        Directory, file prefix, or final Zarr store path.
    season : str | None
        Optional season or month standard name.
    n_members : str | None
        Option to score sub-ensembles: a comma-separated list of sizes (e.g.
        "2,4,6,8,10"), each scored on the first N members of x1 by position, so
        the diagnostics can be read as a function of ensemble size. The bundles
        are stacked along an ``n_members`` dimension coordinated by the size, so
        the sweep lands in the SAME two stores (and the same output directory)
        as a plain run. Sizes larger than the ensemble are clipped to it (with a
        warning) and de-duplicated. None (default) scores the whole ensemble and
        writes no ``n_members`` dimension at all -- byte-identical to a run from
        before this option existed. Ignored (with a warning) if x1 has no member
        dimension.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    _client = _maybe_start_dask(use_dask)

    click.echo(f"Running probabilistic evaluation for variable '{var}'...")
    x0_ds, x1_ds, member_dim, sdims, _scale, _shift = _load_and_prepare_univariate_pair(
        x0, x1, var, None, use_dask
    )

    sizes = _parse_n_members(n_members)
    if sizes is not None and member_dim is None:
        click.echo("WARNING: --n-members ignored (no member dimension in data)")
        sizes = None

    metrics_field, metrics_float = _compute_prob_sweep(
        x0_ds, x1_ds, var, season, sdims, member_dim, sizes
    )

    click.echo(_MSG_COMBINING_SAVING)

    # Computed together, so the x0/x1 reads the stores share are done once
    metrics_path_field = _get_output_path(output, "metrics_prob_field.zarr")
    write_zarr_many(
        {
            metrics_path_field: metrics_field,
            _get_output_path(output, "metrics_prob_float.zarr"): metrics_float,
        },
        mode="w",
        var=var,
    )

    click.echo(f"Saved all probabilistic based metrics to {metrics_path_field} etc...")

    click.echo("Probabilistic-track evaluation complete.")


@main.command()
@click.option(
    "--x0",
    required=True,
    type=click.Path(exists=True),
    help="Path to NetCDF file.",
)
@_OPT_VAR
@_OPT_OUTPUT_ZARR
@click.option(
    "--member-dim",
    type=str,
    default=None,
    help="Name of member dimension if input ensemble prediction.",
)
@click.option(
    "--pool-members",
    type=bool,
    default=True,
    help="If True (default), pool all ensemble members into one threshold; "
    "if False, compute a separate threshold per member, e.g. to study the "
    "ensemble spread separately (cdextremes uses the member given by "
    "--member-num, else the first member of such a file).",
)
@_OPT_RUNTIME
def cdquantiles(
    x0: str,
    var: str,
    output: str,
    member_dim: str | None,
    pool_members: bool,
    use_dask: bool,
) -> None:
    """
    Run the calendar day extreme threshold computation workflow.

    Computes 90th and 10th calendar percentiles for use
    in fn cdextremes().

    Parameters
    ----------
    x0 : str
        Path to ground-truth NetCDF file.
    var : str
        Variable name to evaluate.
    output : str
        Directory for netcdf threshold fields.
    member_dim : str | None
        Name of the member dimension if the input is an ensemble; it is
        renamed to "member".
    pool_members : bool
        If True, pool all members into one threshold field; if False, compute
        one threshold field per member. Ignored when there is no "member"
        dimension. Per-member thresholds can be used to study the ensemble
        spread separately; cdextremes uses the member given by
        --member-num if the file has it, else the first member, with a
        warning.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    _client = _maybe_start_dask(use_dask)

    click.echo(
        f"Running calendar day extreme threshold computation for variable '{var}'..."
    )
    click.echo(f"Loading reference: {x0}")
    x0_ds = load_dataset(x0, chunks="auto" if use_dask else None)

    x0_ds = x0_ds[[var]]

    if isinstance(member_dim, str):
        # Over-ride member dimension to be called "member"
        x0_ds = ensure_member_coords(x0_ds, dim=member_dim, new_name="member")

    pool_dim = None
    if "member" in x0_ds.dims:
        if pool_members:
            click.echo("Pooling all members into a single threshold field")
            pool_dim = "member"
        else:
            click.echo("Computing a separate threshold field per member")

    x0_calendar = _data_calendar(x0_ds)

    # Compute the 90th and 10th cal_day percentiles together: the slow part is
    # a per-grid-point loop in the quantile, which costs the same for two
    # quantiles as for one, and the day-window stack is built only once.
    click.echo("Computing 90th and 10th cal_day percentiles: field... SLOW...")

    var_quantiles = indices.calday_quantile(
        x0_ds, var=var, q=[0.9, 0.1], padding=2, pool_dim=pool_dim
    )
    if use_dask:
        # Compute once, so the two writes below do not each run the whole graph
        var_quantiles = var_quantiles.compute()

    for q, label, ordinal in ((0.9, "90p", "90th"), (0.1, "10p", "10th")):
        quantile_path = _get_output_path(output, f"quantile_var{label}.nc")
        write_netcdf(var_quantiles.sel(quantile=q), quantile_path, var=var)
        click.echo(f"Saved {ordinal} cal_day percentile to {quantile_path}")
        _warn_threshold_year_gaps(
            load_dataset(quantile_path, chunks=None), x0_calendar, var, label
        )


@main.command()
@_OPT_X0
@_OPT_X1
@_OPT_VAR
@_OPT_OUTPUT_ZARR
@click.option(
    "--thresh-path-90p",
    required=True,
    type=str,
    help="Path for netcdf target threshold 90P.",
)
@click.option(
    "--thresh-path-10p",
    required=True,
    type=str,
    help="Path for netcdf target threshold 10P.",
)
@click.option(
    "--thresh-path-pred-90p",
    type=str,
    default=None,
    help="Path for netcdf prediction threshold 90P (default None: use target).",
)
@click.option(
    "--thresh-path-pred-10p",
    type=str,
    default=None,
    help="Path for netcdf prediction threshold 10P (default None: use target).",
)
@_OPT_SEASON
@_OPT_MEMBER_NUM
@_OPT_RUNTIME
def cdextremes(
    x0: str,
    x1: str,
    var: str,
    output: str,
    thresh_path_90p: str,
    thresh_path_10p: str,
    thresh_path_pred_90p: str | None,
    thresh_path_pred_10p: str | None,
    season: str | None,
    member_num: int | None,
    use_dask: bool,
) -> None:
    """
    Run the calendar day extremes evaluation workflow.

    Computes bias of frequencies and spell lengths of extremes relative to
    calendar day percentile thresholds.

    Each threshold file should hold a single realisation (no member
    dimension; a size-1 one is dropped): the prediction threshold is applied
    to every prediction member, as the single target threshold is to the
    target. Per-member prediction thresholds are reduced to the member
    selected with ``member_num`` if the file has it, else to their first
    member with a warning, as they would not be a like for like comparison
    with the target and use a lot of memory.

    The calendar of each threshold file (inferred from its number of days of
    year: 366, 365 or 360) is checked against the calendar of the data it is
    applied to (the target threshold against x0, the prediction threshold
    against x1, after x0 and x1 have been aligned) and converted if they
    do not match, e.g. a threshold computed on "standard" data and applied
    to "360_day" data.

    Parameters
    ----------
    x0 : str
        Path to ground-truth NetCDF file.
    x1 : str
        Path to predictions NetCDF file.
    var : str
        Variable name to evaluate.
    output : str
        Directory, file prefix, or final Zarr store path.
    thresh_path_90p : str
        Path for netcdf 90% threshold file (from fn cdquantiles)
        e.g. quantile_var90p.nc
    thresh_path_10p : str
        Path for netcdf 10% threshold file (from fn cdquantiles)
        e.g. quantile_var10p.nc
    thresh_path_pred_90p : str | None
        Separate file if use prediction based 90% threshold for prediction.
        This can be 1 threshold for all members or a separate threshold for
        each member, but the choice may effect the order of output dims.
    thresh_path_pred_10p : str | None
        Separate file if use prediction based 10% threshold for prediction.
    season : str | None
        Optional season or month standard name.
    member_num : int | None
        Option to evaluate a single member or the ensemble mean.
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        Ignored (with a warning) if x1 has no member dimension.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    _client = _maybe_start_dask(use_dask)

    click.echo(
        f"Running evaluation wrt calendar day thresholds for variable '{var}'..."
    )
    x0_ds, x1_ds, _member_dim, _sdims, _scale, _shift = (
        _load_and_prepare_univariate_pair(x0, x1, var, member_num, use_dask)
    )

    (
        calday_90p_path,
        calday_90p_pred_path,
        calday_10p_path,
        calday_10p_pred_path,
    ) = _resolve_calday_threshold_paths(
        var,
        thresh_path_90p,
        thresh_path_10p,
        thresh_path_pred_90p,
        thresh_path_pred_10p,
    )

    # Threshold files carry no calendar: match each to its data's calendar
    x0_calendar = _data_calendar(x0_ds)
    x1_calendar = _data_calendar(x1_ds)

    targ_var90p_quantile, pred_var90p_quantile = _load_calday_threshold_pair(
        calday_90p_path,
        calday_90p_pred_path,
        var,
        targ_calendar=x0_calendar,
        pred_calendar=x1_calendar,
        member_num=member_num,
    )
    _warn_threshold_nan_days(targ_var90p_quantile, x0_ds, var, season, "target 90p")
    _warn_threshold_nan_days(pred_var90p_quantile, x1_ds, var, season, "pred 90p")
    metrics_90p = _compute_calday_tail_metrics(
        x0_ds,
        x1_ds,
        targ_var90p_quantile,
        pred_var90p_quantile,
        var,
        season,
        relation="gt",
        tail_label="90p",
        spell_index_label="WSDI",
    )

    targ_var10p_quantile, pred_var10p_quantile = _load_calday_threshold_pair(
        calday_10p_path,
        calday_10p_pred_path,
        var,
        targ_calendar=x0_calendar,
        pred_calendar=x1_calendar,
        member_num=member_num,
    )
    _warn_threshold_nan_days(targ_var10p_quantile, x0_ds, var, season, "target 10p")
    _warn_threshold_nan_days(pred_var10p_quantile, x1_ds, var, season, "pred 10p")
    metrics_10p = _compute_calday_tail_metrics(
        x0_ds,
        x1_ds,
        targ_var10p_quantile,
        pred_var10p_quantile,
        var,
        season,
        relation="lt",
        tail_label="10p",
        spell_index_label="CSDI",
    )

    click.echo(_MSG_COMBINING_SAVING)
    metrics = metrics_90p | metrics_10p

    metrics_path = _get_output_path(output, "metrics_cdextremes.zarr")
    write_zarr(metrics, metrics_path, mode="w", var=var)

    click.echo(f"Saved all calday percentile metrics to {metrics_path}")

    click.echo("Calday percentile evaluation complete.")


@main.command()
@_OPT_STANDARD_PAIR
def binaryevents(
    x0: str,
    x1: str,
    var: str,
    output: str,
    season: str | None,
    member_num: int | None,
    use_dask: bool,
) -> None:
    """
    Run the binary-event evaluation workflow.

    Computes SAL scores and Spatial FSS for x1 wrt x0
    for the specified variable and optionally filters both datasets
    to a season/month before computing the scores.

    Parameters
    ----------
    x0 : str
        Path to ground-truth NetCDF file.
    x1 : str
        Path to predictions NetCDF file.
    var : str
        Variable name to evaluate.
    output : str
        Directory, file prefix, or final Zarr store path.
    season : str | None
        Optional season or month standard name.
    member_num : int | None
        Option to evaluate a single member or the ensemble mean.
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        Ignored (with a warning) if x1 has no member dimension.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    _client = _maybe_start_dask(
        use_dask,
        params=dask_scaled_params(memory_per_worker="2GiB") if use_dask else None,
        announce_workers=True,
    )

    click.echo(f"Running binary-event evaluation for variable '{var}'...")
    x0_ds, x1_ds, member_dim, (lat_dim, lon_dim), scale, shift = (
        _load_and_prepare_univariate_pair(
            x0,
            x1,
            var,
            member_num,
            use_dask,
            season_prefilter=season,
        )
    )

    x0_da = x0_ds[var]
    x1_da = x1_ds[var]

    # -------------------
    # pr specific (SFSS and SAL)
    # -------------------

    if var == "pr":
        # Compute Spatial FSS score of daily data (over lat, lon): series
        click.echo(
            "Computing Spatial FSS score of daily data (over lat, lon): series..."
        )
        sfss_ds = compute_sfss2D_xr(
            x1_da,
            x0_da,
            var,
            eThresh=1.0 * scale + shift,
            relation="gt",
            window=3,
            lat_name=lat_dim,
            lon_name=lon_dim,
            member_name=member_dim,
        )

        # Compute SAL scores of daily data (over lat, lon): series
        click.echo("Computing SAL scores of daily data (over lat, lon): series...")
        (
            sal_s_ds,
            sal_a_ds,
            sal_l_ds,
            sal_l1_ds,
            sal_l2_ds,
            sal_targ_num_ds,
            sal_pred_num_ds,
        ) = compute_sal_xr(
            x1_da,
            x0_da,
            var,
            thr_quantile=0.95,
            thr_factor=1 / 15,
            minFac=0.0,
            minsize=0,
            lat_name=lat_dim,
            lon_name=lon_dim,
            member_name=member_dim,
        )

    # Save all binary-event metrics
    click.echo(_MSG_COMBINING_SAVING)

    # Metrics dictionaries
    if var == "pr":
        metrics_series = {
            "sal_s_series": sal_s_ds,
            "sal_a_series": sal_a_ds,
            "sal_l_series": sal_l_ds,
            "sal_l1_series": sal_l1_ds,
            "sal_l2_series": sal_l2_ds,
            "sal_targ_num_series": sal_targ_num_ds,
            "sal_pred_num_series": sal_pred_num_ds,
            "sfss_series": sfss_ds,
        }

        # Store metrics to Zarr

        metrics_path_series = _get_output_path(
            output, "metrics_binary_event_series.zarr"
        )
        write_zarr(metrics_series, metrics_path_series, mode="w", var=var)

        click.echo(f"Saved all binary-event metrics to {metrics_path_series} etc...")

    click.echo("Binary-event evaluation complete.")


if __name__ == "__main__":
    main()
