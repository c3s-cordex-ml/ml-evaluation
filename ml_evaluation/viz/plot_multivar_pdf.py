from collections.abc import Sequence
import os
from typing import Any

import numpy as np
import xarray as xr
import matplotlib

matplotlib.use(
    "Agg"
)  # Improves plotting efficiency. Remove if want to pause code and make plots within run.
import matplotlib.pyplot as plt

from ml_evaluation.transformations import precip_kind_from_magnitude
from ml_evaluation.viz.plot_hexagon import metrics_dir

# Histogram store (written by ``ml-eval slow``) inside each ``<path>/<var>/`` dir.
HIST_STORE = "metrics_slow_hist.zarr"

# Display scale and units per variable. pr is 1.0 because the evaluation now
# writes it in mm/day; stores written in kg m-2 s-1 are spotted by magnitude
# (see _store_scale).
_VAR_SCALE_UNITS: dict[str, tuple[float, str]] = {
    "pr": (1.0, "mm/day"),
    "tas": (1.0, "K"),
    "tasmax": (1.0, "K"),
    "tasmin": (1.0, "K"),
    "uas": (1.0, "m/s"),
    "vas": (1.0, "m/s"),
    "sfcWind": (1.0, "m/s"),
    "psl": (1.0 / 100.0, "hPa"),
    "hurs": (1.0, "%"),
    "rsds": (1.0, "W m-2"),
    "rlds": (1.0, "W m-2"),
}
_DIAG_LEGEND_SPEC: dict[str, tuple[str, str, bool]] = {
    "wdh": ("WDh", "wdh_float", True),
    "fcss": ("FCSS", "fcss_float", False),
    "pss": ("PSS", "pss_float", False),
    "lhd": ("LHD", "lhd_float", False),
}


def _store_scale(variable: str, bin_edges: np.ndarray, scale: float) -> float:
    """
    Display scale for one histogram store.

    pr stores written before every command worked in mm/day may hold a flux
    (kg m-2 s-1): their bin edges stay below 1, so they get the 86400 that
    converts them to mm/day. Other variables keep ``scale``.
    """
    if variable != "pr":
        return scale
    finite = np.abs(bin_edges[np.isfinite(bin_edges)])
    if finite.size and precip_kind_from_magnitude(float(finite.max())) == "flux":
        print("WARNING: pr histogram store looks like kg m-2 s-1: shown in mm/day")
        return 86400.0
    return scale


def _resolve_pdf_output_stem(
    out_fname: str | None,
    season: str,
    variable_list: Sequence[str],
    incl_diag: str | None,
) -> tuple[str, str | None]:
    """
    Resolve the output PNG filename stem and validated diagnostic key.

    Parameters
    ----------
    out_fname : str | None
        Optional explicit filename stem without extension.
    season : str
        Season label used in default filenames.
    variable_list : Sequence[str]
        Variables being plotted.
    incl_diag : str | None
        Optional diagnostic tag to append to legend entries and filename.

    Returns
    -------
    tuple[str, str | None]
        Resolved filename stem and validated diagnostic key (or ``None``).
    """
    valid_diag = incl_diag if incl_diag in _DIAG_LEGEND_SPEC else None
    if not isinstance(out_fname, str):
        stem = f"pdf_hist_{season}_{len(variable_list)}var"
        if len(variable_list) == 1:
            stem = f"{stem}_{variable_list[0]}"
    else:
        stem = out_fname
    if valid_diag is not None:
        stem = f"{stem}_{valid_diag}"
    return stem, valid_diag


def _format_pred_legend(
    base_legend: str,
    ds1: xr.Dataset,
    incl_diag: str | None,
    scale: float,
) -> str:
    """
    Append an optional summary diagnostic score to a prediction legend entry.

    Parameters
    ----------
    base_legend : str
        Base model legend text.
    ds1 : xr.Dataset
        Opened histogram dataset already sliced to the target member.
    incl_diag : str | None
        Validated diagnostic key in ``_DIAG_LEGEND_SPEC``, or ``None``.
    scale : float
        Unit conversion factor applied to ``wdh``.

    Returns
    -------
    str
        Legend string with optional diagnostic suffix.
    """
    if incl_diag is None:
        return base_legend
    label, diag_name, apply_scale = _DIAG_LEGEND_SPEC[incl_diag]
    raw_val = float(ds1["value"].sel(diagnostic=diag_name).load().values[0])
    val = raw_val * scale if apply_scale else raw_val
    return f"{base_legend}, {label}={val:.3f}"


def _plot_variable_pdf_panel(
    ax: Any,
    variable: str,
    input_dir_list: Sequence[str],
    input_target_pred: Sequence[str],
    input_member: Sequence[Any],
    legend_list: Sequence[str],
    color_list: Sequence[Any],
    incl_diag: str | None,
    ymin: float | None,
    log_scale: bool,
) -> None:
    """
    Draw all model/target histogram curves for a single variable subplot.

    Parameters
    ----------
    ax : Any
        Matplotlib Axes object for the variable panel.
    variable : str
        Climate variable name.
    input_dir_list : Sequence[str]
        Model base directories for each plotted curve.
    input_target_pred : Sequence[str]
        ``"TARG"`` or ``"PRED"`` tag for each curve.
    input_member : Sequence[Any]
        Ensemble member index/label for each curve.
    legend_list : Sequence[str]
        Legend label for each curve.
    color_list : Sequence[Any]
        Matplotlib color specification for each curve.
    incl_diag : str | None
        Validated diagnostic tag to append to prediction legends, or ``None``.
    ymin : float | None
        Lower y-axis limit.
    log_scale : bool
        Whether to use a logarithmic density axis.

    Returns
    -------
    None
    """
    bad_tags = sorted({str(t) for t in input_target_pred} - {"TARG", "PRED"})
    if bad_tags:
        raise ValueError(
            f"input_target_pred entries must be 'TARG' or 'PRED', got {bad_tags}"
        )
    scale, units = _VAR_SCALE_UNITS.get(variable, (1.0, ""))
    for idx, base_dir in enumerate(input_dir_list):
        filename1 = os.path.join(metrics_dir(base_dir, variable), HIST_STORE)
        print(filename1)
        if not os.path.isdir(filename1):
            raise ValueError(f"zarr store not found: {filename1}")
        ds1 = xr.open_zarr(filename1).sel(member=input_member[idx])
        ds1_legend = f"{legend_list[idx]}"
        raw_binedges = ds1["value"].sel(diagnostic="bins_hist_series").load().values
        store_scale = _store_scale(variable, raw_binedges, scale)

        if input_target_pred[idx] == "TARG":
            ds1_hist = (
                ds1["value"].sel(diagnostic="targ_hist_series").load().values[:-1]
            )
        else:  # "PRED", checked above
            ds1_hist = (
                ds1["value"].sel(diagnostic="pred_hist_series").load().values[:-1]
            )
            ds1_legend = _format_pred_legend(ds1_legend, ds1, incl_diag, store_scale)

        ds1_binedges = raw_binedges * store_scale
        ax.stairs(
            ds1_hist,
            ds1_binedges,
            label=ds1_legend,
            linewidth=1,
            color=color_list[idx],
        )

    if log_scale:
        ax.set_yscale("log")
    ax.set_ylim([ymin, None])
    ax.set_title(variable)
    ax.set_xlabel(units)
    ax.set_ylabel("Density")
    ax.legend()


def plot_pdf_multi_model_mvar(
    input_dir_list: Sequence[str],
    input_target_pred: Sequence[str],
    input_member: Sequence[Any],
    legend_list: Sequence[str],
    color_list: Sequence[Any],
    variable_list: Sequence[str],
    out_dir: str | None = None,
    out_fname: str | None = None,
    season: str = "ANN",
    incl_diag: str | None = None,
    ymin: float | None = None,
    log_scale: bool = True,
) -> None:
    """
    Plot histograms (PDFs) directly from zarr histogram stores.

    One subplot is drawn per variable (2 columns, as many rows as needed;
    a single panel if only one variable). Within each subplot, one histogram
    line is drawn per entry in ``input_dir_list``. The figure is saved as a PNG
    to ``os.path.join(out_dir, out_fname + ".png")``.

    Parameters
    ----------
    input_dir_list : Sequence[str]
        Model base directories, one entry per line to plot.
    input_target_pred : Sequence[str]
        One entry per directory: ``'TARG'`` or ``'PRED'``.
    input_member : Sequence[Any]
        Ensemble member to select from each zarr file.
    legend_list : Sequence[str]
        Legend label for each line.
    color_list : Sequence[Any]
        Matplotlib colour for each line.
    variable_list : Sequence[str]
        Variables to plot, one subplot each.
    out_dir : str | None, optional
        Output directory (created if missing; defaults to current working directory).
    out_fname : str | None, optional
        Output filename without ``".png"``.
    season : str, default "ANN"
        Season label used only in the default output filename.
    incl_diag : str | None, optional
        Summary diagnostic (``'wdh'``, ``'fcss'``, ``'pss'``, ``'lhd'``) to append
        to each ``'PRED'`` legend label and output filename.
    ymin : float | None, optional
        Lower limit of the density y-axis.
    log_scale : bool, default True
        If True, use a logarithmic y-axis.

    Returns
    -------
    None
    """
    num_variables = len(variable_list)
    resolved_dir = out_dir if isinstance(out_dir, str) else ""
    print(resolved_dir)
    if resolved_dir:
        os.makedirs(resolved_dir, exist_ok=True)

    stem, valid_diag = _resolve_pdf_output_stem(
        out_fname, season, variable_list, incl_diag
    )

    if num_variables == 1:
        nrows, ncols, figure_size = 1, 1, (5, 4)
    else:
        nrows, ncols, figure_size = int(np.ceil(num_variables / 2)), 2, (8, 10)

    _, axes = plt.subplots(
        nrows, ncols, figsize=figure_size, layout="constrained", squeeze=False
    )
    flat_axes = axes.flatten()
    for jj, variable in enumerate(variable_list):
        _plot_variable_pdf_panel(
            flat_axes[jj],
            variable,
            input_dir_list,
            input_target_pred,
            input_member,
            legend_list,
            color_list,
            valid_diag,
            ymin,
            log_scale,
        )

    plt.savefig(os.path.join(resolved_dir, stem + ".png"))
    plt.close("all")


# Backwards-compatible alias preserving legacy camelCase function name.
plot_pdf_multi_model_Mvar = plot_pdf_multi_model_mvar
