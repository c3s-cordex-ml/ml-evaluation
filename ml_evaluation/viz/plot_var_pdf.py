# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

"""
Per-variable *PDF histogram* figures for ML RCM emulators.

The distribution-view twin of ``plot_var_skill_scorecard``: the same
``{label: path}`` model spec and the same ``<path>/<var>/`` layout, but instead
of a models x metrics heatmap each figure overlays the stored histograms
(``metrics_slow_hist.zarr``, written by ``ml-eval slow``) of every model's
prediction on the ground-truth target. Drawing is delegated to
``plot_multivar_pdf.plot_pdf_multi_model_Mvar``; this module only translates the
path spec into that function's parallel-list arguments.

  * one line per model = that model's ``pred_hist_series``
  * one black line     = the ``targ_hist_series`` of the reference model (the
                         first entry of ``paths`` by default) -- every model is
                         scored against the same RCM truth, so one target line
                         is enough.

By default one PNG is written per variable; ``combined=True`` puts every
variable on its own panel of a single figure instead.

Locating the data
-----------------
As in ``plot_hexagon``, models come from an explicit ``{label: path}`` spec and
one variable's stores are read from ``<path>/<var>/``; ``season`` is a label for
the file name only.

Public API
----------
plot_var_pdf(paths, out, variables, *, season, member_num, combined, ...)
    One PNG per variable (or one multi-panel PNG), one line per entry of ``paths``.

Example
-------
    from ml_evaluation.viz.plot_var_pdf import plot_var_pdf
    plot_var_pdf(
        {
            "UNet-single": "/.../SINGV-RCM_EC-Earth3_2041-2060/annual",
            "ResDiff-v3":  "/.../RESDIFF-RCM_EC-Earth3_2041-2060/annual",
            "DownViT":     "/.../DOWNVIT-RCM_EC-Earth3_2041-2060/annual",
        },
        "/.../FIGURES/pdf",
        ["pr", "tasmax"],
        incl_diag="wdh",
    )
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import os
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from ml_evaluation.viz.plot_hexagon import metrics_dir, normalize_paths
from ml_evaluation.viz.plot_multivar_pdf import HIST_STORE, plot_pdf_multi_model_mvar

TARGET_LABEL = "Ground truth"
TARGET_COLOR = "black"


def _has_hist(base: str, var: str) -> bool:
    return os.path.isdir(os.path.join(metrics_dir(base, var), HIST_STORE))


def _default_colors(n: int) -> list:
    """``n`` model colours from the tab10 cycle (black is kept for the target)."""
    cmap = plt.get_cmap("tab10")
    if isinstance(cmap, ListedColormap) and isinstance(cmap.colors, (list, tuple)):
        cycle = cmap.colors
        return [cycle[i % len(cycle)] for i in range(n)]
    return [cmap(i / max(n - 1, 1)) for i in range(n)]


def _render(
    by_label,
    models,
    variables,
    out,
    filename,
    *,
    reference,
    target_label,
    colors,
    member_num,
    season,
    incl_diag,
    ymin,
    log_scale,
):
    """One ``plot_pdf_multi_model_Mvar`` call: target line + one line per model.

    Each model's base directory is passed as-is; ``plot_pdf_multi_model_Mvar``
    reads ``<path>/<var>/`` for every variable itself.
    """
    entries = [(reference, "TARG", target_label, TARGET_COLOR)]
    entries += [(m, "PRED", m, colors[m]) for m in models]

    plot_pdf_multi_model_mvar(
        input_dir_list=[by_label[m] for m, *_ in entries],
        input_target_pred=[tp for _, tp, _, _ in entries],
        input_member=[member_num] * len(entries),
        legend_list=[lbl for *_, lbl, _ in entries],
        color_list=[c for *_, c in entries],
        variable_list=list(variables),
        out_dir=out,
        out_fname=filename,
        season=season,
        incl_diag=incl_diag,
        ymin=ymin,
        log_scale=log_scale,
    )
    # plot_pdf_multi_model_Mvar appends the diagnostic tag and the extension.
    stem = filename + (
        f"_{incl_diag}" if incl_diag in {"wdh", "fcss", "pss", "lhd"} else ""
    )
    path = os.path.join(out, stem + ".png")
    print(f"[var-pdf] {path}  (models: {', '.join(models)})")
    return path


def _resolve_color_map(
    by_label: dict[str, str],
    colors: Mapping[str, Any] | Sequence[Any] | None,
) -> dict[str, Any]:
    """
    Build and validate a ``{model_label: color}`` mapping for all models.

    Parameters
    ----------
    by_label : dict[str, str]
        Ordered mapping of model labels to base directories.
    colors : Mapping[str, Any] | Sequence[Any] | None
        Explicit color mapping, ordered color sequence, or ``None`` for tab10 defaults.

    Returns
    -------
    dict[str, Any]
        Validated color mapping covering every key in ``by_label``.
    """
    if colors is None:
        resolved: dict[str, Any] = dict(zip(by_label, _default_colors(len(by_label))))
    elif isinstance(colors, Mapping):
        resolved = dict(colors)
    else:
        resolved = dict(zip(by_label, colors))
    missing = [m for m in by_label if m not in resolved]
    if missing:
        raise ValueError(f"no colour given for: {', '.join(missing)}")
    return resolved


def _resolve_pdf_filename(
    group: list[str],
    variables: list[str],
    season: str,
    filename: str | None,
) -> str:
    """
    Compute the output PNG stem for a single-variable or combined PDF plot.

    Parameters
    ----------
    group : list[str]
        Variables included in the current figure.
    variables : list[str]
        All variables requested in the call.
    season : str
        Season label embedded in default filenames.
    filename : str | None
        Optional user-supplied filename stem override.

    Returns
    -------
    str
        Output filename stem without extension.
    """
    if len(group) != 1:
        return filename or f"var_pdf_{len(group)}var_{season}"
    if filename is None:
        return f"var_pdf_{group[0]}_{season}"
    return f"{filename}_{group[0]}" if len(variables) > 1 else filename


def plot_var_pdf(
    paths: Any,
    out: str,
    variables: Iterable[str],
    *,
    season: str = "annual",
    member_num: int = 0,
    reference: str | None = None,
    target_label: str = TARGET_LABEL,
    colors: Mapping[str, Any] | Sequence[Any] | None = None,
    combined: bool = False,
    filename: str | None = None,
    incl_diag: str | None = None,
    ymin: float | None = None,
    log_scale: bool = True,
) -> list[str]:
    """
    Plot model-vs-target PDF histograms for an explicit set of paths.

    Parameters
    ----------
    paths : Any
        ``{label: path}`` mapping or sequence (see ``plot_hexagon.normalize_paths``);
        ``path`` is the model's base directory and one variable's histogram store is
        read from ``<path>/<var>/metrics_slow_hist.zarr``.
    out : str
        Output directory for the PNGs.
    variables : Iterable[str]
        Variables to plot.
    season : str, default "annual"
        Label only -- output file name.
    member_num : int, default 0
        Realisation whose histogram is plotted (``>= 0``).
    reference : str | None, optional
        Label (key of ``paths``) whose ``targ_hist_series`` is drawn as ground truth.
    target_label : str, default TARGET_LABEL
        Legend entry for the ground-truth line.
    colors : Mapping[str, Any] | Sequence[Any] | None, optional
        ``{label: colour}`` or a sequence in ``paths`` order. Default: tab10.
    combined : bool, default False
        False writes one PNG per variable; True writes one multi-panel PNG.
    filename : str | None, optional
        Output file stem, without extension.
    incl_diag : str | None, optional
        Distribution-distance score (``"wdh"``, ``"fcss"``, ``"pss"``, ``"lhd"``)
        to append to each model's legend entry and filename.
    ymin : float | None, optional
        Lower y-limit (useful with ``log_scale``).
    log_scale : bool, default True
        Log-scaled density axis.

    Returns
    -------
    list[str]
        Paths of the PNGs written.
    """
    if member_num < 0:
        raise ValueError("member_num must be >= 0 for histograms.")
    var_list = list(variables)
    if not var_list:
        raise ValueError("variables must name at least one variable.")

    by_label = normalize_paths(paths)
    if reference is not None and reference not in by_label:
        raise KeyError(f"reference {reference!r} is not a label of paths.")

    color_map = _resolve_color_map(by_label, colors)
    common = dict(
        target_label=target_label,
        colors=color_map,
        member_num=member_num,
        season=season,
        incl_diag=incl_diag,
        ymin=ymin,
        log_scale=log_scale,
    )
    groups = [var_list] if combined else [[v] for v in var_list]

    written: list[str] = []
    for group in groups:
        models = [m for m in by_label if all(_has_hist(by_label[m], v) for v in group)]
        tag = group[0] if len(group) == 1 else ", ".join(group)
        if not models:
            print(f"[var-pdf] {tag}: no model has {HIST_STORE} — skipping.")
            continue
        ref = reference or models[0]
        if not all(_has_hist(by_label[ref], v) for v in group):
            print(f"[var-pdf] {tag}: reference {ref!r} has no {HIST_STORE} — skipping.")
            continue

        fname = _resolve_pdf_filename(group, var_list, season, filename)
        written.append(
            _render(by_label, models, group, out, fname, reference=ref, **common)
        )
    return written
