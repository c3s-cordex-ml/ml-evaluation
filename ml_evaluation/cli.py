# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

import os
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
)
from ml_evaluation.transformations import (
    align_dims,
    convert_threshold_units,
    spatial_dims,
    spatial_dims_present,
    standardize_precip_units,
    ensure_member_coords,
)

BENCHMARK_MEMBER_SEED = 42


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
    align_leap_days: str | None,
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
    align_leap_days : str | None
        Passed to ``load_dataset``.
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
    ds2 = load_dataset(
        path, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )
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


@main.command()
@click.option(
    "--x0",
    required=True,
    type=click.Path(exists=True),
    help="Path to ground-truth NetCDF file.",
)
@click.option(
    "--x1",
    required=True,
    type=click.Path(exists=True),
    help="Path to predictions NetCDF file.",
)
@click.option("--var", required=True, type=str, help="Variable name to evaluate.")
@click.option(
    "--output",
    required=True,
    type=str,
    help="Directory or file path for the output Zarr results.",
)
@click.option(
    "--season",
    type=str,
    default=None,
    help="Optional season/month to filter (e.g., DJF, MAM, JJA, SON, JAN).",
)
@click.option(
    "--align-leap-days",
    type=str,
    default=None,
    help="Option to align datasets to standard calendar by filling missing leap days.",
)
@click.option(
    "--member-num",
    type=int,
    default=None,
    help="Option to load just a single member (for ensemble predictions).",
)
@click.option(
    "--force-load",
    type=bool,
    default=False,
    help="Option to load data into memory for quick testing of small datasets.",
)
@click.option(
    "--use-dask",
    type=bool,
    default=False,
    help="Option to use Dask for parallel processing.",
)
def fast(
    x0: str,
    x1: str,
    var: str,
    output: str,
    season: str | None,
    align_leap_days: str | None,
    member_num: int | None,
    force_load: bool,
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
    align_leap_days : str | None
        Options to align datasets to standard calendar by filling missing leap days.
    member_num : int | None
        Option to evaluate a single member or the ensemble mean.
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        Ignored (with a warning) if x1 has no member dimension.
    force_load : bool
        Option to load data into memory for quick testing of small datasets.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    if use_dask:
        from dask.distributed import Client

        _client = Client(**dask_default_params)
        click.echo("Using dask")

    click.echo(f"Running fast-track evaluation for variable '{var}'...")
    click.echo(f"Loading reference: {x0}")
    x0_ds = load_dataset(
        x0, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )

    click.echo(f"Loading prediction: {x1}")
    x1_ds = load_dataset(
        x1, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )

    x0_ds = x0_ds[[var]]
    x1_ds = x1_ds[[var]]

    # Check for different pr units in target vs prediction
    if var == "pr":
        if x1_ds["pr"].max() > 1 and x0_ds["pr"].max() < 1:
            click.echo(
                "WARNING: pr converted x1 from mm/day to kg/m2/s to match target"
            )
            x1_ds["pr"] = x1_ds["pr"] / 86400.0
        if x1_ds["pr"].max() < 1 and x0_ds["pr"].max() > 1:
            click.echo(
                "WARNING: pr converted x1 from kg/m2/s to mm/day to match target"
            )
            x1_ds["pr"] = x1_ds["pr"] * 86400.0

    if var == "pr" or var == "hurs" or var == "rlds" or var == "rsds":
        if x1_ds[var].min() < 0:
            click.echo(f"WARNING: pred {var} has neg values: clip to min 0.0")
            x1_ds[var] = x1_ds[var].clip(min=0.0)
    if var == "hurs":
        if x1_ds[var].max() > 100:
            click.echo(f"WARNING: pred {var} has values > 100: clip to max 100.0")
            x1_ds[var] = x1_ds[var].clip(max=100.0)

    x0_ds, x1_ds, member_dim = align_dims(x0_ds, x1_ds, member=member_num)
    # Horizontal dims of THIS variable: (lat, lon) on a regular grid,
    # (y, x) on a curvilinear one where lat/lon are 2-D coordinates.
    sdims = spatial_dims(x1_ds, var)

    # Force loading when testing on smaller datasets so quick to run
    # Works well on 6 years 3 members
    if force_load:
        x0_ds.load()
        x1_ds.load()

    scale, shift = convert_threshold_units(x0_ds, var)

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
    click.echo("Combining and saving metrics...")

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

    metrics_path_field = _get_output_path(output, "metrics_fast_field.zarr")
    write_zarr(metrics_field, metrics_path_field, mode="w", var=var)

    metrics_path_float = _get_output_path(output, "metrics_fast_float.zarr")
    write_zarr(metrics_float, metrics_path_float, mode="w", var=var)

    if var == "pr":
        metrics_pr_path = _get_output_path(output, "metrics_fast_pr_field.zarr")
        write_zarr(metrics_pr_field, metrics_pr_path, mode="w", var=var)

    metrics_psd_path = _get_output_path(output, "metrics_fast_psd.zarr")
    write_zarr(metrics_psd, metrics_psd_path, mode="w", var=var)

    metrics_tpsd_path = _get_output_path(output, "metrics_fast_tpsd.zarr")
    write_zarr(metrics_tpsd, metrics_tpsd_path, mode="w", var=var)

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
@click.option(
    "--season",
    type=str,
    default=None,
    help="Optional season/month to filter (e.g., DJF, MAM, JJA, SON, JAN).",
)
@click.option(
    "--align-leap-days",
    type=str,
    default=None,
    help="Options to align datasets to standard calendar by filling missing leap days.",
)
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
@click.option(
    "--force-load",
    type=bool,
    default=False,
    help="Option to load data into memory for quick testing of small datasets.",
)
@click.option(
    "--use-dask",
    type=bool,
    default=False,
    help="Option to use Dask for parallel processing.",
)
def benchmark(
    x0: str,
    x1: str,
    var: str,
    output: str,
    season: str | None,
    align_leap_days: str | None,
    max_members: int,
    force_load: bool,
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
    align_leap_days : str | None
        Options to align datasets to standard calendar by filling missing leap days.
    max_members : int
        Maximum number of ensemble members (randomly selected) used when x1 is
        an ensemble. Use 1 to evaluate a single random member.
    force_load : bool
        Option to load data into memory for quick testing of small datasets.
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
    if use_dask:
        from dask.distributed import Client

        _client = Client(**dask_default_params)
        click.echo("Using dask")

    click.echo(f"Running benchmark evaluation for variable '{var}'...")
    click.echo(f"Loading reference: {x0}")
    x0_ds = load_dataset(
        x0, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )[[var]]
    click.echo(f"Loading prediction: {x1}")
    x1_ds = load_dataset(
        x1, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )[[var]]

    # Ensemble size
    extra_dims = set(x1_ds.dims) - set(x0_ds.dims)
    member_dim = extra_dims.pop() if len(extra_dims) == 1 else None
    n_members = x1_ds.sizes[member_dim] if member_dim is not None else 1

    # Draw a random subset of up to `max_members`
    members = None
    if member_dim is not None and n_members > 1:
        rng = np.random.default_rng(BENCHMARK_MEMBER_SEED)
        order = rng.permutation(n_members)
        subset = np.sort(order[:max_members])
        # The single member metrics (ralsd, bias_annstd) is drawn from the same subset
        single_pos = int(np.searchsorted(subset, order[0]))
        x1_ds = x1_ds.isel({member_dim: subset})
        members = subset.tolist()
        click.echo(f"Members used: {members} (single member: {int(order[0])})")

    # Drop the member dimension if the file has a single member
    if member_dim is not None and n_members == 1:
        members = [0]
        x1_ds = x1_ds.squeeze(member_dim, drop=True)
        member_dim = None

    # Ensure dimensions are aligned
    x0_ds, x1_ds, member_dim = align_dims(x0_ds, x1_ds)

    # Spatial dimensions.
    sdims = spatial_dims(x1_ds, var)

    # Ensure precipitation is in mm/day
    if var == "pr":
        x0_ds = standardize_precip_units(x0_ds, var)
        x1_ds = standardize_precip_units(x1_ds, var)

    if var == "pr" or var == "hurs" or var == "rlds" or var == "rsds":
        if x1_ds[var].min() < 0:
            click.echo(f"WARNING: pred {var} has neg values: clip to min 0.0")
            x1_ds[var] = x1_ds[var].clip(min=0.0)
    if var == "hurs":
        if x1_ds[var].max() > 100:
            click.echo(f"WARNING: pred {var} has values > 100: clip to max 100.0")
            x1_ds[var] = x1_ds[var].clip(max=100.0)

    # Force loading when testing on smaller datasets so quick to run
    if force_load:
        x0_ds.load()
        x1_ds.load()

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
    click.echo("Combining and saving metrics...")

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
@click.option("--var", required=True, type=str, help="Variable name to evaluate.")
@click.option(
    "--output",
    required=True,
    type=str,
    help="Directory or file path for the output Zarr results.",
)
@click.option(
    "--season",
    type=str,
    default=None,
    help="Optional season/month to filter for the field/series/float metrics "
    "(the month store always spans all 12 months).",
)
@click.option(
    "--align-leap-days",
    type=str,
    default=None,
    help="Option to align datasets to standard calendar by filling missing leap days.",
)
@click.option(
    "--member-num",
    type=int,
    default=None,
    help="Option to run on a single member (for ensemble predictions).",
)
@click.option(
    "--force-load",
    type=bool,
    default=False,
    help="Option to load data into memory for quick testing of small datasets.",
)
@click.option(
    "--use-dask",
    type=bool,
    default=False,
    help="Option to use Dask for parallel processing.",
)
def signal(
    hist: str,
    fut: str,
    var: str,
    output: str,
    season: str | None,
    align_leap_days: str | None,
    member_num: int | None,
    force_load: bool,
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
    align_leap_days : str | None
        Options to align datasets to standard calendar by filling missing leap days.
    member_num : int | None
        Option to evaluate a single member or the ensemble mean of the source.
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        None (default) also collapses any member dimension to the ensemble mean.
        Ignored (with a warning) if the data has no member dimension.
    force_load : bool
        Option to load data into memory for quick testing of small datasets.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    if use_dask:
        from dask.distributed import Client

        _client = Client(**dask_default_params)
        click.echo("Using dask")

    click.echo(f"Running climate-change-signal workflow for variable '{var}'...")
    chunks = "auto" if use_dask else None
    click.echo(f"Loading hist: {hist}")
    hist_ds = canonicalize_units(
        load_dataset(hist, align_leap_days=align_leap_days, chunks=chunks)[[var]], var
    )
    click.echo(f"Loading fut: {fut}")
    fut_ds = canonicalize_units(
        load_dataset(fut, align_leap_days=align_leap_days, chunks=chunks)[[var]], var
    )
    # Optionally reduce a member dimension (select one member); member == -1 or
    # None fall through to the ensemble mean taken inside compute_signal.
    hist_ds = _select_member(hist_ds, var, member_num)
    fut_ds = _select_member(fut_ds, var, member_num)
    # Snap the future grid to the historical one so field arithmetic lines up.
    fut_ds = snap_grid(hist_ds, fut_ds)

    if force_load:
        hist_ds.load()
        fut_ds.load()

    if var == "pr" or var == "hurs" or var == "rlds" or var == "rsds":
        if hist_ds[var].min() < 0:
            click.echo(f"WARNING: hist {var} has neg values: clip to min 0.0")
            hist_ds[var] = hist_ds[var].clip(min=0.0)
        if fut_ds[var].min() < 0:
            click.echo(f"WARNING: fut {var} has neg values: clip to min 0.0")
            fut_ds[var] = fut_ds[var].clip(min=0.0)
    if var == "hurs":
        if hist_ds[var].max() > 100:
            click.echo("WARNING: hist {var} has values > 100: clip to max 100.0")
            hist_ds[var] = hist_ds[var].clip(max=100.0)
        if fut_ds[var].max() > 100:
            click.echo("WARNING: fut {var} has values > 100: clip to max 100.0")
            fut_ds[var] = fut_ds[var].clip(max=100.0)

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

    click.echo("Combining and saving metrics...")
    field_path = _get_output_path(output, "metrics_signal_field.zarr")
    write_zarr(field, field_path, mode="w", var=var)
    series_path = _get_output_path(output, "metrics_signal_series.zarr")
    write_zarr(series, series_path, mode="w", var=var)
    month_path = _get_output_path(output, "metrics_signal_month.zarr")
    write_zarr(month, month_path, mode="w", var=var)
    float_path = _get_output_path(output, "metrics_signal_float.zarr")
    write_zarr(flt, float_path, mode="w", var=var)

    click.echo(f"Saved all signal metrics to {field_path} etc...")
    click.echo("Climate-change-signal workflow complete.")


@main.command()
@click.option(
    "--x0",
    required=True,
    type=click.Path(exists=True),
    help="Path to ground-truth NetCDF file.",
)
@click.option(
    "--x1",
    required=True,
    type=click.Path(exists=True),
    help="Path to predictions NetCDF file.",
)
@click.option("--var", required=True, type=str, help="Variable name to evaluate.")
@click.option(
    "--output",
    required=True,
    type=str,
    help="Directory or file path for the output Zarr results.",
)
@click.option(
    "--season",
    type=str,
    default=None,
    help="Optional season/month to filter (e.g., DJF, MAM, JJA, SON, JAN).",
)
@click.option(
    "--align-leap-days",
    type=str,
    default=None,
    help="Option to align datasets to standard calendar by filling missing leap days.",
)
@click.option(
    "--member-num",
    type=int,
    default=None,
    help="Option to run on a single member (for ensemble predictions).",
)
@click.option(
    "--force-load",
    type=bool,
    default=False,
    help="Option to load data into memory for quick testing of small datasets.",
)
@click.option(
    "--use-dask",
    type=bool,
    default=False,
    help="Option to use Dask for parallel processing.",
)
def slow(
    x0: str,
    x1: str,
    var: str,
    output: str,
    season: str | None,
    align_leap_days: str | None,
    member_num: int | None,
    force_load: bool,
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
    align_leap_days : str | None
        Options to align datasets to standard calendar by filling missing leap days.
    member_num : int | None
        Option to evaluate a single member or the ensemble mean.
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        Ignored (with a warning) if x1 has no member dimension.
    force_load : bool
        Option to load data into memory for quick testing of small datasets.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    if use_dask:
        from dask.distributed import Client

        _client = Client(**dask_default_params)
        click.echo("Using dask")

    click.echo(f"Running slow-track evaluation for variable '{var}'...")
    click.echo(f"Loading reference: {x0}")
    x0_ds = load_dataset(
        x0, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )
    click.echo(f"Loading prediction: {x1}")
    x1_ds = load_dataset(
        x1, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )

    x0_ds = x0_ds[[var]]
    x1_ds = x1_ds[[var]]

    # Check for different pr units in target vs prediction
    if var == "pr":
        if x1_ds["pr"].max() > 1 and x0_ds["pr"].max() < 1:
            click.echo(
                "WARNING: pr converted x1 from mm/day to kg/m2/s to match target"
            )
            x1_ds["pr"] = x1_ds["pr"] / 86400.0
        if x1_ds["pr"].max() < 1 and x0_ds["pr"].max() > 1:
            click.echo(
                "WARNING: pr converted x1 from kg/m2/s to mm/day to match target"
            )
            x1_ds["pr"] = x1_ds["pr"] * 86400.0

    if var == "pr" or var == "hurs" or var == "rlds" or var == "rsds":
        if x1_ds[var].min() < 0:
            click.echo(f"WARNING: pred {var} has neg values: clip to min 0.0")
            x1_ds[var] = x1_ds[var].clip(min=0.0)
    if var == "hurs":
        if x1_ds[var].max() > 100:
            click.echo(f"WARNING: pred {var} has values > 100: clip to max 100.0")
            x1_ds[var] = x1_ds[var].clip(max=100.0)

    x0_ds, x1_ds, member_dim = align_dims(x0_ds, x1_ds, member=member_num)
    # Horizontal dims of THIS variable: (lat, lon) on a regular grid,
    # (y, x) on a curvilinear one where lat/lon are 2-D coordinates.
    sdims = spatial_dims(x1_ds, var)

    # Force loading when testing on smaller datasets so quick to run
    # Works well on 6 years 3 members
    if force_load:
        x0_ds.load()
        x1_ds.load()

    scale, shift = convert_threshold_units(x0_ds, var)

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
    click.echo("Combining and saving metrics...")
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

    metrics_path_field = _get_output_path(output, "metrics_slow_field.zarr")
    write_zarr(metrics, metrics_path_field, mode="w", var=var)

    metrics_path_series = _get_output_path(output, "metrics_slow_series.zarr")
    write_zarr(metrics_series, metrics_path_series, mode="w", var=var)

    metrics_tcoh_path = _get_output_path(output, "metrics_slow_tcoh.zarr")
    write_zarr(metrics_tcoh, metrics_tcoh_path, mode="w", var=var)

    if var == "pr":
        metrics_pr_path = _get_output_path(output, "metrics_slow_pr_field.zarr")
        write_zarr(metrics_pr_field, metrics_pr_path, mode="w", var=var)

    if var == "tasmax":
        metrics_tx_path = _get_output_path(output, "metrics_slow_tasmax_field.zarr")
        write_zarr(metrics_tasmax, metrics_tx_path, mode="w", var=var)

    if var == "tasmin":
        metrics_tn_path = _get_output_path(output, "metrics_slow_tasmin_field.zarr")
        write_zarr(metrics_tasmin, metrics_tn_path, mode="w", var=var)

    metrics_hist_path = _get_output_path(output, "metrics_slow_hist.zarr")
    write_zarr(metrics_hist, metrics_hist_path, mode="w", var=var)

    click.echo(f"Saved all slow-track metrics to {metrics_path_field} etc...")

    click.echo("Slow-track evaluation complete.")


@main.command()
@click.option(
    "--x0",
    required=True,
    type=click.Path(exists=True),
    help="Path to ground-truth NetCDF file.",
)
@click.option(
    "--x1",
    required=True,
    type=click.Path(exists=True),
    help="Path to predictions NetCDF file.",
)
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
@click.option("--var", required=True, type=str, help="Variable name to evaluate.")
@click.option("--var2", required=True, type=str, help="2nd Variable name to evaluate.")
@click.option(
    "--output",
    required=True,
    type=str,
    help="Directory or file path for the output Zarr results.",
)
@click.option(
    "--season",
    type=str,
    default=None,
    help="Optional season/month to filter (e.g., DJF, MAM, JJA, SON, JAN).",
)
@click.option(
    "--align-leap-days",
    type=str,
    default=None,
    help="Option to align datasets to standard calendar by filling missing leap days.",
)
@click.option(
    "--member-num",
    type=int,
    default=None,
    help="Option to load just a single member (for ensemble predictions).",
)
@click.option(
    "--force-load",
    type=bool,
    default=False,
    help="Option to load data into memory for quick testing of small datasets.",
)
@click.option(
    "--use-dask",
    type=bool,
    default=False,
    help="Option to use Dask for parallel processing.",
)
def multivar(
    x0: str,
    x1: str,
    x0_var2: str | None,
    x1_var2: str | None,
    var: str,
    var2: str,
    output: str,
    season: str | None,
    align_leap_days: str | None,
    member_num: int | None,
    force_load: bool,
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
    align_leap_days : str | None
        Options to align datasets to standard calendar by filling missing leap days.
    member_num : int | None
        Option to evaluate a single member or the ensemble mean.
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        Ignored (with a warning) if x1 has no member dimension.
    force_load : bool
        Option to load data into memory for quick testing of small datasets.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    if use_dask:
        from dask.distributed import Client

        _client = Client(**dask_default_params)
        click.echo("Using dask")

    click.echo(f"Running multi-variate evaluation for variables '{var}', '{var2}'...")
    click.echo(f"Loading reference: {x0}")
    x0_ds = load_dataset(
        x0, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )
    click.echo(f"Loading prediction: {x1}")
    x1_ds = load_dataset(
        x1, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )

    # Optionally read var2 from separate files
    if x0_var2 is not None:
        click.echo(f"Loading reference for {var2}: {x0_var2}")
        x0_ds = _merge_var2(x0_ds, x0_var2, var, var2, align_leap_days, use_dask)
    if x1_var2 is not None:
        click.echo(f"Loading prediction for {var2}: {x1_var2}")
        x1_ds = _merge_var2(x1_ds, x1_var2, var, var2, align_leap_days, use_dask)

    # Keep only the two variables of interest (coords are retained)
    x0_ds = x0_ds[[var, var2]]
    x1_ds = x1_ds[[var, var2]]

    # Check for different pr units in target vs prediction
    if var == "pr" or var2 == "pr":
        if x1_ds["pr"].max() > 1 and x0_ds["pr"].max() < 1:
            click.echo("WARNING: pr converted from mm/day to kg/m2/s")
            x1_ds["pr"] = x1_ds["pr"] / 86400.0
        if x1_ds["pr"].max() < 1 and x0_ds["pr"].max() > 1:
            click.echo(
                "WARNING: pr converted x1 from kg/m2/s to mm/day to match target"
            )
            x1_ds["pr"] = x1_ds["pr"] * 86400.0

    if var == "pr" or var == "hurs" or var == "rlds" or var == "rsds":
        if x1_ds[var].min() < 0:
            click.echo(f"WARNING: pred {var} has neg values: clip to min 0.0")
            x1_ds[var] = x1_ds[var].clip(min=0.0)
    if var == "hurs":
        if x1_ds[var].max() > 100:
            click.echo(f"WARNING: pred {var} has values > 100: clip to max 100.0")
            x1_ds[var] = x1_ds[var].clip(max=100.0)

    if var2 == "pr" or var2 == "hurs" or var2 == "rlds" or var2 == "rsds":
        if x1_ds[var2].min() < 0:
            click.echo(f"WARNING: pred {var2} has neg values: clip to min 0.0")
            x1_ds[var2] = x1_ds[var2].clip(min=0.0)
    if var2 == "hurs":
        if x1_ds[var2].max() > 100:
            click.echo("WARNING: pred {var2} has values > 100: clip to max 100.0")
            x1_ds[var2] = x1_ds[var2].clip(max=100.0)

    x0_ds, x1_ds, member_dim = align_dims(x0_ds, x1_ds, member=member_num)
    # Horizontal dims of THIS variable: (lat, lon) on a regular grid,
    # (y, x) on a curvilinear one where lat/lon are 2-D coordinates.
    sdims = spatial_dims(x1_ds, var)

    # Force loading when testing on smaller datasets so quick to run
    # Works well on 6 years 3 members
    if force_load:
        x0_ds.load()
        x1_ds.load()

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
    click.echo("Combining and saving metrics...")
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

    metrics_path = _get_output_path(output, "metrics_mv_field.zarr")
    write_zarr(metrics, metrics_path, mode="w", var=f"{var}_{var2}")

    metrics_path_float = _get_output_path(output, "metrics_mv_float.zarr")
    write_zarr(metrics_float, metrics_path_float, mode="w", var=f"{var}_{var2}")

    if {var, var2} == {"tasmax", "tasmin"}:
        metrics_dtr = {
            "targ_maxdtr_field": targf_maxdtr_ds,
            "pred_maxdtr_field": predf_maxdtr_ds,
            "bias_maxdtr_field": biasf_maxdtr_ds,
        }
        metrics_dtr_path = _get_output_path(output, "metrics_dtr_field.zarr")
        write_zarr(metrics_dtr, metrics_dtr_path, mode="w", var=f"{var}_{var2}")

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
@click.option(
    "--x0",
    required=True,
    type=click.Path(exists=True),
    help="Path to ground-truth NetCDF file.",
)
@click.option(
    "--x1",
    required=True,
    type=click.Path(exists=True),
    help="Path to predictions NetCDF file.",
)
@click.option("--var", required=True, type=str, help="Variable name to evaluate.")
@click.option(
    "--output",
    required=True,
    type=str,
    help="Directory or file path for the output Zarr results.",
)
@click.option(
    "--season",
    type=str,
    default=None,
    help="Optional season/month to filter (e.g., DJF, MAM, JJA, SON, JAN).",
)
@click.option(
    "--align-leap-days",
    type=str,
    default=None,
    help="Option to align datasets to standard calendar by filling missing leap days.",
)
@click.option(
    "--n-members",
    type=str,
    default=None,
    help="Comma-separated sub-ensemble sizes to score (e.g. '2,4,6,8,10'); the "
    "results are stacked along an 'n_members' dimension. Default: the whole "
    "ensemble, with no such dimension.",
)
@click.option(
    "--force-load",
    type=bool,
    default=False,
    help="Option to load data into memory for quick testing of small datasets.",
)
@click.option(
    "--use-dask",
    type=bool,
    default=False,
    help="Option to use Dask for parallel processing.",
)
def prob(
    x0: str,
    x1: str,
    var: str,
    output: str,
    season: str | None,
    align_leap_days: str | None,
    n_members: str | None,
    force_load: bool,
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
    align_leap_days : str | None
        Options to align datasets to standard calendar by filling missing leap days.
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
    force_load : bool
        Option to load data into memory for quick testing of small datasets.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    if use_dask:
        from dask.distributed import Client

        _client = Client(**dask_default_params)
        click.echo("Using dask")

    click.echo(f"Running probabilistic evaluation for variable '{var}'...")
    click.echo(f"Loading reference: {x0}")
    x0_ds = load_dataset(
        x0, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )
    click.echo(f"Loading prediction: {x1}")
    x1_ds = load_dataset(
        x1, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )

    x0_ds = x0_ds[[var]]
    x1_ds = x1_ds[[var]]

    # Check for different pr units in target vs prediction
    if var == "pr":
        if x1_ds["pr"].max() > 1 and x0_ds["pr"].max() < 1:
            click.echo(
                "WARNING: pr converted x1 from mm/day to kg/m2/s to match target"
            )
            x1_ds["pr"] = x1_ds["pr"] / 86400.0
        if x1_ds["pr"].max() < 1 and x0_ds["pr"].max() > 1:
            click.echo(
                "WARNING: pr converted x1 from kg/m2/s to mm/day to match target"
            )
            x1_ds["pr"] = x1_ds["pr"] * 86400.0

    if var == "pr" or var == "hurs" or var == "rlds" or var == "rsds":
        if x1_ds[var].min() < 0:
            click.echo(f"WARNING: pred {var} has neg values: clip to min 0.0")
            x1_ds[var] = x1_ds[var].clip(min=0.0)
    if var == "hurs":
        if x1_ds[var].max() > 100:
            click.echo(f"WARNING: pred {var} has values > 100: clip to max 100.0")
            x1_ds[var] = x1_ds[var].clip(max=100.0)

    x0_ds, x1_ds, member_dim = align_dims(x0_ds, x1_ds, member=None)
    sdims = spatial_dims(x1_ds, var)

    # The sub-ensemble sweep: which member counts to score. None = the ensemble
    # as it comes, which is the single-bundle behaviour of a plain run.
    sizes = _parse_n_members(n_members)
    if sizes is not None and member_dim is None:
        click.echo("WARNING: --n-members ignored (no member dimension in data)")
        sizes = None

    # Force loading when testing on smaller datasets so quick to run
    # Works well on 6 years 3 members
    if force_load:
        x0_ds.load()
        x1_ds.load()

    scale, shift = convert_threshold_units(x0_ds, var)

    if sizes is None:
        nmem = x1_ds.sizes[member_dim]
        metrics_field, metrics_float = _prob_metrics(
            x0_ds, x1_ds, var, season, sdims, nmem
        )
    else:
        # One pass per size, off the SINGLE load of x1 above: clip to what the
        # ensemble actually has, then drop the duplicates that clipping can
        # create (e.g. "8,10" on a 6-member ensemble is one 6-member score).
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
        metrics_field = _stack_over_n_members(field_bundles, scored)
        metrics_float = _stack_over_n_members(float_bundles, scored)

    # Save all fast-track metrics
    click.echo("Combining and saving metrics...")

    metrics_path_field = _get_output_path(output, "metrics_prob_field.zarr")
    write_zarr(metrics_field, metrics_path_field, mode="w", var=var)

    metrics_path_float = _get_output_path(output, "metrics_prob_float.zarr")
    write_zarr(metrics_float, metrics_path_float, mode="w", var=var)

    click.echo(f"Saved all probabilistic based metrics to {metrics_path_field} etc...")

    click.echo("Probabilistic-track evaluation complete.")


@main.command()
@click.option(
    "--x0",
    required=True,
    type=click.Path(exists=True),
    help="Path to NetCDF file.",
)
@click.option("--var", required=True, type=str, help="Variable name to evaluate.")
@click.option(
    "--output",
    required=True,
    type=str,
    help="Directory or file path for the output Zarr results.",
)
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
    "if False, compute a separate threshold per member.",
)
@click.option(
    "--align-leap-days",
    type=str,
    default=None,
    help="Option to align datasets to standard calendar by filling missing leap days.",
)
@click.option(
    "--force-load",
    type=bool,
    default=False,
    help="Option to load data into memory for quick testing of small datasets.",
)
@click.option(
    "--use-dask",
    type=bool,
    default=False,
    help="Option to use Dask for parallel processing.",
)
def cdquantiles(
    x0: str,
    var: str,
    output: str,
    member_dim: str | None,
    pool_members: bool,
    align_leap_days: str | None,
    force_load: bool,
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
        dimension.
    align_leap_days : str | None
        Options to align datasets to standard calendar by filling missing leap days.
    force_load : bool
        Option to load data into memory for quick testing of small datasets.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    if use_dask:
        from dask.distributed import Client

        _client = Client(**dask_default_params)
        click.echo("Using dask")

    click.echo(
        f"Running calendar day extreme threshold computation for variable '{var}'..."
    )
    click.echo(f"Loading reference: {x0}")
    x0_ds = load_dataset(
        x0, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )

    x0_ds = x0_ds[[var]]

    # Force loading when testing on smaller datasets so quick to run
    # Works well on 6 years
    if force_load:
        x0_ds.load()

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

    # Compute Bias of freq gt 90th cal_day percentile: field
    click.echo("Computing Target 90th cal_day percentile: field... SLOW...")

    var_quantile = indices.calday_quantile(
        x0_ds, var=var, q=0.9, padding=2, pool_dim=pool_dim
    )
    var90p_quantile_path = _get_output_path(output, "quantile_var90p.nc")
    write_netcdf(var_quantile, var90p_quantile_path, var=var)
    click.echo(f"Saved Target 90th cal_day percentile to {var90p_quantile_path}")

    # Compute time Bias of freq timesteps lt 10th cal_day percentile: field
    click.echo("Computing Target 10th cal_day percentile: field... SLOW...")

    var_quantile = indices.calday_quantile(
        x0_ds, var=var, q=0.1, padding=2, pool_dim=pool_dim
    )
    var10p_quantile_path = _get_output_path(output, "quantile_var10p.nc")
    write_netcdf(var_quantile, var10p_quantile_path, var=var)
    click.echo(f"Saved Target 10th cal_day percentile to {var10p_quantile_path}")


@main.command()
@click.option(
    "--x0",
    required=True,
    type=click.Path(exists=True),
    help="Path to ground-truth NetCDF file.",
)
@click.option(
    "--x1",
    required=True,
    type=click.Path(exists=True),
    help="Path to predictions NetCDF file.",
)
@click.option("--var", required=True, type=str, help="Variable name to evaluate.")
@click.option(
    "--output",
    required=True,
    type=str,
    help="Directory or file path for the output Zarr results.",
)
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
@click.option(
    "--season",
    type=str,
    default=None,
    help="Optional season/month to filter (e.g., DJF, MAM, JJA, SON, JAN).",
)
@click.option(
    "--align-leap-days",
    type=str,
    default=None,
    help="Option to align datasets to standard calendar by filling missing leap days.",
)
@click.option(
    "--member-num",
    type=int,
    default=None,
    help="Option to load just a single member (for ensemble predictions).",
)
@click.option(
    "--force-load",
    type=bool,
    default=False,
    help="Option to load data into memory for quick testing of small datasets.",
)
@click.option(
    "--use-dask",
    type=bool,
    default=False,
    help="Option to use Dask for parallel processing.",
)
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
    align_leap_days: str | None,
    member_num: int | None,
    force_load: bool,
    use_dask: bool,
) -> None:
    """
    Run the calendar day extremes evaluation workflow.

    Computes bias of frequencies and spell lengths of extremes relative to
    calendar day percentile thresholds.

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
    align_leap_days : str | None
        Options to align datasets to standard calendar by filling missing leap days.
    member_num : int | None
        Option to evaluate a single member or the ensemble mean.
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        Ignored (with a warning) if x1 has no member dimension.
    force_load : bool
        Option to load data into memory for quick testing of small datasets.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    if use_dask:
        from dask.distributed import Client

        _client = Client(**dask_default_params)
        click.echo("Using dask")

    click.echo(
        f"Running evaluation wrt calendar day thresholds for variable '{var}'..."
    )
    click.echo(f"Loading reference: {x0}")
    x0_ds = load_dataset(
        x0, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )
    click.echo(f"Loading prediction: {x1}")
    x1_ds = load_dataset(
        x1, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )

    x0_ds = x0_ds[[var]]
    x1_ds = x1_ds[[var]]

    # Check for different pr units in target vs prediction
    if var == "pr":
        if x1_ds["pr"].max() > 1 and x0_ds["pr"].max() < 1:
            click.echo(
                "WARNING: pr converted x1 from mm/day to kg/m2/s to match target"
            )
            x1_ds["pr"] = x1_ds["pr"] / 86400.0
        if x1_ds["pr"].max() < 1 and x0_ds["pr"].max() > 1:
            click.echo(
                "WARNING: pr converted x1 from kg/m2/s to mm/day to match target"
            )
            x1_ds["pr"] = x1_ds["pr"] * 86400.0

    if var == "pr" or var == "hurs" or var == "rlds" or var == "rsds":
        if x1_ds[var].min() < 0:
            click.echo(f"WARNING: pred {var} has neg values: clip to min 0.0")
            x1_ds[var] = x1_ds[var].clip(min=0.0)
    if var == "hurs":
        if x1_ds[var].max() > 100:
            click.echo(f"WARNING: pred {var} has values > 100: clip to max 100.0")
            x1_ds[var] = x1_ds[var].clip(max=100.0)

    x0_ds, x1_ds, member_dim = align_dims(x0_ds, x1_ds, member=member_num)
    # Horizontal dims of THIS variable: (lat, lon) on a regular grid,
    # (y, x) on a curvilinear one where lat/lon are 2-D coordinates.

    # Force loading when testing on smaller datasets so quick to run
    # Works well on 6 years 3 members
    if force_load:
        x0_ds.load()
        x1_ds.load()

    calday_90p_path = thresh_path_90p
    calday_10p_path = thresh_path_10p

    if not os.path.isfile(calday_90p_path) or not os.path.isfile(calday_10p_path):
        click.echo(
            f"Target threshold files do not exist: {calday_90p_path}; {calday_10p_path}. "
            f"Use track cdquantiles to compute these for variable {var}."
        )
        raise ValueError(
            f"Target threshold files do not exist: {calday_90p_path}; {calday_10p_path}. "
            f"Use track cdquantiles to compute these for variable {var}."
        )

    if isinstance(thresh_path_pred_90p, str):
        calday_90p_pred_path = thresh_path_pred_90p
        if not os.path.isfile(calday_90p_pred_path):
            click.echo(
                f"Pred threshold file doesn't exist: {calday_90p_pred_path}. "
                f"Use track cdquantiles to compute this for variable {var}."
            )
            raise ValueError(
                f"Pred threshold file doesn't exist: {calday_90p_pred_path}. "
                f"Use track cdquantiles to compute this for variable {var}."
            )
    else:
        calday_90p_pred_path = calday_90p_path

    if isinstance(thresh_path_pred_10p, str):
        calday_10p_pred_path = thresh_path_pred_10p
        if not os.path.isfile(calday_10p_pred_path):
            click.echo(
                f"Pred threshold file doesn't exist: {calday_10p_pred_path}. "
                f"Use track cdquantiles to compute this for variable {var}."
            )
            raise ValueError(
                f"Pred threshold file doesn't exist: {calday_10p_pred_path}. "
                f"Use track cdquantiles to compute this for variable {var}."
            )
    else:
        calday_10p_pred_path = calday_10p_path

    # ------ 90th Percentile Threshold ------

    targ_var90p_quantile = load_dataset(
        calday_90p_path,
        chunks=None,  # "auto" if use_dask else None
    )
    click.echo(f"Loaded target threshold file: {calday_90p_path}")

    if len(targ_var90p_quantile[var].dims) < 3:
        click.echo(
            f"WARNING: expected at least 3 dimensions but got: {targ_var90p_quantile[var].dims}"
        )

    pred_var90p_quantile = load_dataset(
        calday_90p_pred_path,
        chunks=None,  # "auto" if use_dask else None
    )
    click.echo(f"Loaded pred threshold file: {calday_90p_pred_path}")

    if len(pred_var90p_quantile[var].dims) < 3:
        click.echo(
            f"WARNING: expected at least 3 dimensions but got: {pred_var90p_quantile[var].dims}"
        )

    targ_var90p_quantile, pred_var90p_quantile, member_dim = align_dims(
        targ_var90p_quantile, pred_var90p_quantile, member=member_num
    )

    # Compute Bias of freq gt 90th cal_day percentile: field
    click.echo("Computing Bias of freq gt 90th cal_day percentile: field...")
    biasf_freq90p_ds, targf_freq90p_ds, predf_freq90p_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.ann_freq_wrt_array,
        x0_index_kwargs={"threshold": targ_var90p_quantile},
        x1_index_kwargs={"threshold": pred_var90p_quantile},
        relation="gt",
        cmean=True,
        output_index=True,
    )

    # Compute Bias of WSDI (freq of days in spell of length > 6): field
    click.echo("Computing Bias of WSDI (freq of days in spell of length > 6): field...")
    biasf_wsdi90p_ds, targf_wsdi90p_ds, predf_wsdi90p_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.ann_spellfreq_wrt_array,
        x0_index_kwargs={"threshold": targ_var90p_quantile},
        x1_index_kwargs={"threshold": pred_var90p_quantile},
        min_length=6,
        relation="gt",
        cmean=True,
        output_index=True,
    )

    # Compute Bias of max spell duration index (over time): field
    click.echo("Computing Bias of max spell duration index (over time): field...")
    biasf_spell90p_ds, targf_spell90p_ds, predf_spell90p_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.ann_maxspell_wrt_array,
        x0_index_kwargs={"threshold": targ_var90p_quantile},
        x1_index_kwargs={"threshold": pred_var90p_quantile},
        relation="gt",
        cmean=True,
        output_index=True,
    )

    metrics_90p = {
        "bias_freq90p_field": biasf_freq90p_ds,
        "bias_WSDI90p_field": biasf_wsdi90p_ds,
        "bias_spell90p_field": biasf_spell90p_ds,
        "targ_freq90p_field": targf_freq90p_ds,
        "pred_freq90p_field": predf_freq90p_ds,
        "targ_WSDI90p_field": targf_wsdi90p_ds,
        "pred_WSDI90p_field": predf_wsdi90p_ds,
        "targ_spell90p_field": targf_spell90p_ds,
        "pred_spell90p_field": predf_spell90p_ds,
    }

    # ------ 10th Percentile Threshold ------

    targ_var10p_quantile = load_dataset(
        calday_10p_path,
        chunks=None,  # "auto" if use_dask else None
    )
    click.echo(f"Loaded target threshold file: {calday_10p_path}")

    if len(targ_var10p_quantile[var].dims) < 3:
        click.echo(
            f"WARNING: expected at least 3 dimensions but got: {targ_var10p_quantile[var].dims}"
        )

    pred_var10p_quantile = load_dataset(
        calday_10p_pred_path,
        chunks=None,  # "auto" if use_dask else None
    )
    click.echo(f"Loaded pred threshold file: {calday_10p_pred_path}")

    if len(pred_var10p_quantile[var].dims) < 3:
        click.echo(
            f"WARNING: expected at least 3 dimensions but got: {pred_var10p_quantile[var].dims}"
        )

    targ_var10p_quantile, pred_var10p_quantile, member_dim = align_dims(
        targ_var10p_quantile, pred_var10p_quantile, member=member_num
    )

    # Compute time Bias of freq timesteps lt 10th cal_day percentile: field
    click.echo("Computing Bias of freq lt 10th cal_day percentile: field...")
    biasf_freq10p_ds, targf_freq10p_ds, predf_freq10p_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.ann_freq_wrt_array,
        x0_index_kwargs={"threshold": targ_var10p_quantile},
        x1_index_kwargs={"threshold": pred_var10p_quantile},
        relation="lt",
        cmean=True,
        output_index=True,
    )

    # Compute Bias of CSDI (freq of days in spell of length > 6): field
    click.echo("Computing Bias of CSDI (freq of days in spell of length > 6): field...")
    biasf_csdi10p_ds, targf_csdi10p_ds, predf_csdi10p_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.ann_spellfreq_wrt_array,
        x0_index_kwargs={"threshold": targ_var10p_quantile},
        x1_index_kwargs={"threshold": pred_var10p_quantile},
        min_length=6,
        relation="lt",
        cmean=True,
        output_index=True,
    )

    # Compute Bias of max spell duration index (over time): field
    click.echo("Computing Bias of max spell duration index (over time): field...")
    biasf_spell10p_ds, targf_spell10p_ds, predf_spell10p_ds = bias_index(
        x0_ds,
        x1_ds,
        var=var,
        season=season,
        index_fn=indices.ann_maxspell_wrt_array,
        x0_index_kwargs={"threshold": targ_var10p_quantile},
        x1_index_kwargs={"threshold": pred_var10p_quantile},
        relation="lt",
        cmean=True,
        output_index=True,
    )

    metrics_10p = {
        "bias_freq10p_field": biasf_freq10p_ds,
        "bias_CSDI10p_field": biasf_csdi10p_ds,
        "bias_spell10p_field": biasf_spell10p_ds,
        "targ_freq10p_field": targf_freq10p_ds,
        "pred_freq10p_field": predf_freq10p_ds,
        "targ_CSDI10p_field": targf_csdi10p_ds,
        "pred_CSDI10p_field": predf_csdi10p_ds,
        "targ_spell10p_field": targf_spell10p_ds,
        "pred_spell10p_field": predf_spell10p_ds,
    }

    click.echo("Combining and saving metrics...")
    metrics = metrics_90p | metrics_10p

    metrics_path = _get_output_path(output, "metrics_cdextremes.zarr")
    write_zarr(metrics, metrics_path, mode="w", var=var)

    click.echo(f"Saved all calday percentile metrics to {metrics_path}")

    click.echo("Calday percentile evaluation complete.")


@main.command()
@click.option(
    "--x0",
    required=True,
    type=click.Path(exists=True),
    help="Path to ground-truth NetCDF file.",
)
@click.option(
    "--x1",
    required=True,
    type=click.Path(exists=True),
    help="Path to predictions NetCDF file.",
)
@click.option("--var", required=True, type=str, help="Variable name to evaluate.")
@click.option(
    "--output",
    required=True,
    type=str,
    help="Directory or file path for the output Zarr results.",
)
@click.option(
    "--season",
    type=str,
    default=None,
    help="Optional season/month to filter (e.g., DJF, MAM, JJA, SON, JAN).",
)
@click.option(
    "--align-leap-days",
    type=str,
    default=None,
    help="Option to align datasets to standard calendar by filling missing leap days.",
)
@click.option(
    "--member-num",
    type=int,
    default=None,
    help="Option to load just a single member (for ensemble predictions).",
)
@click.option(
    "--force-load",
    type=bool,
    default=False,
    help="Option to load data into memory for quick testing of small datasets.",
)
@click.option(
    "--use-dask",
    type=bool,
    default=False,
    help="Option to use Dask for parallel processing.",
)
def binaryevents(
    x0: str,
    x1: str,
    var: str,
    output: str,
    season: str | None,
    align_leap_days: str | None,
    member_num: int | None,
    force_load: bool,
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
    align_leap_days : str | None
        Options to align datasets to standard calendar by filling missing leap days.
    member_num : int | None
        Option to evaluate a single member or the ensemble mean.
        - member == -1 : compute the ensemble mean over all members.
        - member >= 0  : select that single member by integer position.
        Ignored (with a warning) if x1 has no member dimension.
    force_load : bool
        Option to load data into memory for quick testing of small datasets.
    use_dask : bool
        Option to use Dask for parallel processing.

    Returns
    -------
    None
    """
    if use_dask:
        from dask.distributed import Client

        # SAL/FSS tasks are small and CPU-bound: use more, smaller workers
        params = dask_scaled_params(memory_per_worker="2GiB")
        _client = Client(**params)
        click.echo(f"Using dask ({params['n_workers']} workers)")

    click.echo(f"Running binary-event evaluation for variable '{var}'...")
    click.echo(f"Loading reference: {x0}")
    x0_ds = load_dataset(
        x0, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )
    click.echo(f"Loading prediction: {x1}")
    x1_ds = load_dataset(
        x1, align_leap_days=align_leap_days, chunks="auto" if use_dask else None
    )

    x0_ds = x0_ds[[var]]
    x1_ds = x1_ds[[var]]

    # Check for different pr units in target vs prediction
    if var == "pr":
        if x1_ds["pr"].max() > 1 and x0_ds["pr"].max() < 1:
            click.echo(
                "WARNING: pr converted x1 from mm/day to kg/m2/s to match target"
            )
            x1_ds["pr"] = x1_ds["pr"] / 86400.0
        if x1_ds["pr"].max() < 1 and x0_ds["pr"].max() > 1:
            click.echo(
                "WARNING: pr converted x1 from kg/m2/s to mm/day to match target"
            )
            x1_ds["pr"] = x1_ds["pr"] * 86400.0

    if var == "pr" or var == "hurs" or var == "rlds" or var == "rsds":
        if x1_ds[var].min() < 0:
            click.echo(f"WARNING: pred {var} has neg values: clip to min 0.0")
            x1_ds[var] = x1_ds[var].clip(min=0.0)
    if var == "hurs":
        if x1_ds[var].max() > 100:
            click.echo(f"WARNING: pred {var} has values > 100: clip to max 100.0")
            x1_ds[var] = x1_ds[var].clip(max=100.0)

    x0_ds, x1_ds, member_dim = align_dims(x0_ds, x1_ds, member=member_num)
    # Horizontal dims of THIS variable: (lat, lon) on a regular grid,
    # (rlat, rlon) / (y, x) on a curvilinear one where lat/lon are 2-D coords.
    lat_dim, lon_dim = spatial_dims(x1_ds, var)

    # SAL and FSS have no season argument, so filter the time series here
    # (before any loading) so all daily scores use only the requested season/month.
    if season is not None:
        click.echo(f"Filtering data to season/month '{season}'...")
        x0_ds = filter_by_monthseason(x0_ds, season)
        x1_ds = filter_by_monthseason(x1_ds, season)

    # Force loading when testing on smaller datasets so quick to run
    # Works well on 6 years 3 members
    if force_load:
        x0_ds.load()
        x1_ds.load()

    scale, shift = convert_threshold_units(x0_ds, var)

    x0_da = x0_ds[var]
    x1_da = x1_ds[var]

    # -------------------
    # pr specific (SAL)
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
    click.echo("Combining and saving metrics...")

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
