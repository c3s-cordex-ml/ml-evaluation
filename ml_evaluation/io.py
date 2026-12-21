# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

import glob
import os
import warnings
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import xarray as xr

from ml_evaluation.metadata import apply_cf_metadata
from ml_evaluation.signature import sign_artifact
from ml_evaluation.transformations import relabel_missing_leap_days

dask_default_params: dict[str, Any] = dict(
    n_workers=4, threads_per_worker=1, memory_limit="4GiB"
)


def dask_scaled_params(
    memory_per_worker: str = "4GiB", max_memory_fraction: float = 0.75
) -> dict[str, Any]:
    """
    Local dask cluster parameters with as many single-threaded workers as the
    available CPUs and memory allow.

    For commands whose tasks are small and CPU-bound (e.g. per-field scores),
    where more, smaller workers beat the fixed ``dask_default_params``.

    Parameters
    ----------
    memory_per_worker : str
        Memory limit of each worker, e.g. "2GiB".
    max_memory_fraction : float
        Fraction of the available memory the workers may use in total.

    Returns
    -------
    dict
        Keyword arguments for ``dask.distributed.Client``.
    """
    from dask.system import CPU_COUNT
    from dask.utils import parse_bytes
    from distributed.system import MEMORY_LIMIT

    # Both respect CPU affinity / cgroup limits (e.g. on a batch system)
    by_memory = int(
        max_memory_fraction * MEMORY_LIMIT // parse_bytes(memory_per_worker)
    )
    n_workers = max(1, min(CPU_COUNT, by_memory))
    return dict(
        n_workers=n_workers, threads_per_worker=1, memory_limit=memory_per_worker
    )


def get_output_path(base: str, suffix: str) -> str:
    """
    Construct the output file path based on a base path and a suffix.

    If the base path is an existing directory, the suffix is appended as a filename.
    Otherwise, the base path is treated as a file prefix, and the suffix is appended.

    Parameters
    ----------
    base : str
        The base output directory or file prefix.
    suffix : str
        The suffix to append (e.g. 'mean_bias.nc').

    Returns
    -------
    str
        The constructed file path.
    """
    if os.path.isdir(base):
        return os.path.join(base, suffix)
    return f"{base}_{suffix}"


def load_dataset(
    path: str,
    chunks: str | dict[str, int] | None = None,
) -> xr.Dataset:
    """
    Load one or several NetCDF files into an xarray Dataset.

    Reads a NetCDF dataset from the specified file path. A dataset labelled
    with a leap-day calendar (e.g. "standard") but holding no 29 February is
    relabelled "noleap" (see
    :func:`ml_evaluation.transformations.relabel_missing_leap_days`). Other
    calendars are not changed here:
    :func:`ml_evaluation.transformations.align_dims` converts a reference and
    a prediction to a common calendar.

    If ``path`` contains glob wildcards (``*``, ``?`` or ``[``), all matching
    files are concatenated along ``time`` and sorted by time, e.g. to
    evaluate several test periods (2041-2060 and 2080-2099) at once. As for a
    single file, the arrays are Dask-backed only when ``chunks`` is given
    (``xr.open_mfdataset``); with ``chunks=None`` the files are opened with
    ``xr.open_dataset`` and combined without Dask.

    Parameters
    ----------
    path : str
        The absolute or relative path to the NetCDF file, or a glob pattern
        matching several NetCDF files.
    chunks : str | dict[str, int] | None, optional
        Chunk sizes to use for Dask chunking (default is None).

    Returns
    -------
    xr.Dataset
        The loaded NetCDF dataset.

    Raises
    ------
    FileNotFoundError
        If ``path`` is a glob pattern that matches no file.
    ValueError
        If the combined files contain duplicated time stamps (e.g. overlapping
        periods).
    """
    if any(char in path for char in "*?["):
        files = sorted(glob.glob(path))
        if not files:
            raise FileNotFoundError(f"No files match the pattern: {path}")
        combine_kwargs: dict[str, Any] = dict(
            concat_dim="time",
            data_vars="minimal",
            coords="minimal",
            compat="override",
            join="exact",
        )
        if chunks is None:
            # open_mfdataset always returns Dask arrays, even with
            # chunks=None: combine plain (non-Dask) datasets instead
            dataset = xr.combine_nested(
                [xr.open_dataset(f) for f in files], **combine_kwargs
            )
        else:
            dataset = xr.open_mfdataset(
                files, combine="nested", chunks=chunks, **combine_kwargs
            )
        dataset = dataset.sortby("time")
        if "time" in dataset.indexes and not dataset.indexes["time"].is_unique:
            raise ValueError(
                f"Duplicated time stamps after combining {len(files)} files "
                f"matching '{path}'. Check that the files do not overlap in time."
            )
    else:
        dataset = xr.open_dataset(path, chunks=chunks)
    dataset = relabel_missing_leap_days(dataset, source=path)
    warn_incomplete_years(dataset, source=path)
    return dataset


def incomplete_years(dataset: xr.Dataset) -> dict[int, tuple[Any, Any]]:
    """
    Find calendar years that the time axis does not cover from start to end.

    A year is complete when its first time step falls on its first day
    (1 January) and its last time step falls on its last day (31 December, or
    30 December in a 360-day calendar). Gaps inside a year are not checked.

    Parameters
    ----------
    dataset : xr.Dataset
        Dataset with a decoded ``time`` coordinate.

    Returns
    -------
    dict[int, tuple[Any, Any]]
        Incomplete years mapped to their first and last time steps. Empty if
        every year is complete or there is no ``time`` index.
    """
    if "time" not in dataset.indexes or dataset.sizes["time"] == 0:
        return {}
    times = dataset.indexes["time"]
    if not hasattr(times, "year"):  # time not decoded as dates
        return {}
    one_day = timedelta(days=1)
    result: dict[int, tuple[Any, Any]] = {}
    for year in sorted(set(times.year)):
        in_year = times[times.year == year]
        first, last = in_year.min(), in_year.max()
        starts = (first - one_day).year != year
        ends = (last + one_day).year != year
        if not (starts and ends):
            result[int(year)] = (first, last)
    return result


def warn_incomplete_years(dataset: xr.Dataset, source: str = "dataset") -> None:
    """
    Warn when the time axis contains incomplete calendar years.

    Annual indices (annual extremes, counts, interannual variability, ...)
    treat every calendar year present as a full year, so a partial year is
    weighted like a full one and biases them.

    Parameters
    ----------
    dataset : xr.Dataset
        Dataset with a decoded ``time`` coordinate.
    source : str, default "dataset"
        Name of the data source used in the warning message.
    """
    partial = incomplete_years(dataset)
    if not partial:
        return
    details = ", ".join(
        f"{year} ({first.strftime('%Y-%m-%d')} to {last.strftime('%Y-%m-%d')})"
        for year, (first, last) in partial.items()
    )
    warnings.warn(
        f"{source} contains incomplete calendar years: {details}. Annual "
        "indices count these as full years, which biases them; consider "
        "restricting the data to whole years.",
        UserWarning,
        stacklevel=3,
    )


def prepare_diagnostics(
    diagnostics: dict[str, Any],
    var: str,
) -> xr.Dataset:
    """
    Consolidate a dictionary of diagnostics into a single Dataset.

    Combines multiple diagnostic/index outputs (Datasets, DataArrays,
    or scalars) along a new 'diagnostic' dimension. The resulting
    Dataset contains a single variable named 'value'.

    Parameters
    ----------
    diagnostics : dict[str, Any]
        Dictionary mapping diagnostic names to their computed values.
    var : str
        The variable name to extract from Dataset elements.

    Returns
    -------
    xr.Dataset
        The consolidated dataset with a single 'value' variable.
    """
    da_list: list[xr.DataArray] = []
    names: list[str] = []

    for name, item in diagnostics.items():
        names.append(name)
        if isinstance(item, xr.Dataset):
            da_list.append(item[var])
        elif isinstance(item, xr.DataArray):
            da_list.append(item)
        else:
            da_list.append(xr.DataArray(float(item)))

    da_concat = xr.concat(
        da_list, dim="diagnostic", coords="minimal", compat="override"
    )
    da_concat = da_concat.assign_coords(diagnostic=names)
    return xr.Dataset({"value": da_concat})


def _prepare_annotated_dataset(
    dataset: xr.Dataset | xr.DataArray | dict[str, Any],
    var: str | None,
) -> xr.Dataset:
    """
    Normalize input diagnostics into an in-memory CF-annotated ``xr.Dataset``.

    Converts diagnostic dictionaries and DataArrays to a consolidated Dataset,
    loads lazy arrays into memory, and applies CF-1.8 metadata attributes.

    Parameters
    ----------
    dataset : xr.Dataset | xr.DataArray | dict[str, Any]
        Input dataset, dataarray, or diagnostic dictionary.
    var : str | None
        Variable name to extract when ``dataset`` is a dictionary and to use
        as CF metadata context.

    Returns
    -------
    xr.Dataset
        Loaded Dataset annotated with CF-1.8 metadata.
    """
    if isinstance(dataset, dict):
        if var is None:
            raise ValueError(
                "var must be specified when dataset is a dictionary of diagnostics."
            )
        ds = prepare_diagnostics(dataset, var)
    elif isinstance(dataset, xr.DataArray):
        ds = xr.Dataset({"value": dataset})
    else:
        ds = dataset
    return apply_cf_metadata(ds.load(), original_var=var)


def write_netcdf(
    dataset: xr.Dataset | xr.DataArray | dict[str, Any],
    path: str,
    var: str | None = None,
) -> None:
    """
    Save an xarray Dataset or DataArray to a NetCDF file.

    Writes the provided dataset (or dictionary of diagnostics) to the
    designated file path in NetCDF format, with optimized chunks
    and compression, and generates a sibling ``.sig`` HMAC signature file.

    Parameters
    ----------
    dataset : xr.Dataset | xr.DataArray | dict[str, Any]
        The dataset, dataarray, or diagnostic dictionary to write.
    path : str
        The output file path.
    var : str | None, optional
        The variable name to extract if `dataset` is a dictionary (default is None).

    Returns
    -------
    None
    """
    from ml_evaluation.chunking import get_optimized_chunks

    ds = _prepare_annotated_dataset(dataset, var)

    encoding = {}
    if "value" in ds:
        chunks = get_optimized_chunks(ds, "value")
        encoding["value"] = {"zlib": True, "complevel": 5, "chunksizes": chunks}

    ds.to_netcdf(path, encoding=encoding)
    sign_artifact(Path(path))


def write_zarr(
    dataset: xr.Dataset | xr.DataArray | dict[str, Any],
    path: str,
    mode: Literal["w", "w-", "a", "a-", "r+", "r"] = "w",
    var: str | None = None,
) -> None:
    """
    Save an xarray Dataset or DataArray to a Zarr store.

    Writes the provided dataset (or dictionary of diagnostics) to the
    designated file path in Zarr format, with optimized chunks
    and compression, and generates a sibling ``.sig`` HMAC signature file.

    Parameters
    ----------
    dataset : xr.Dataset | xr.DataArray | dict[str, Any]
        The dataset, dataarray, or diagnostic dictionary to write.
    path : str
        The output Zarr store path.
    mode : str, default 'w'
        The persistence mode to use when writing the store.
    var : str | None, optional
        The variable name to extract if `dataset` is a dictionary (default is None).

    Returns
    -------
    None
    """
    from ml_evaluation.chunking import get_optimized_chunks

    ds = _prepare_annotated_dataset(dataset, var)

    encoding = {}
    if "value" in ds:
        chunks = get_optimized_chunks(ds, "value")
        encoding["value"] = {
            "chunks": chunks,
            "compressors": [{"name": "zstd", "configuration": {"level": 5}}],
        }

    ds.to_zarr(path, encoding=encoding, mode=mode)
    sign_artifact(Path(path))


def _coerce_scalar_json_value(name: str, item: Any, var: str | None) -> float | None:
    """
    Convert a single diagnostic item into a JSON-serializable float or ``None``.

    Parameters
    ----------
    name : str
        Diagnostic identifier used in error messages.
    item : Any
        Scalar number, 0-D DataArray, or Dataset containing ``var``.
    var : str | None
        Variable name to select when ``item`` is a Dataset.

    Returns
    -------
    float | None
        Finite float value, or ``None`` when the numeric value is NaN.
    """
    import math

    if isinstance(item, xr.Dataset):
        if var is None:
            raise ValueError("var must be specified for Dataset diagnostics.")
        item = item[var]
    if isinstance(item, xr.DataArray):
        if item.ndim != 0:
            raise ValueError(
                f"Diagnostic '{name}' is not a scalar (dims: {item.dims})."
            )
        item = item.load().item()
    number = float(item)
    return None if math.isnan(number) else number


def write_json(
    metrics: dict[str, Any],
    path: str,
    var: str | None = None,
    attrs: dict[str, Any] | None = None,
) -> None:
    """
    Save a dictionary of scalar diagnostics to a JSON file.

    Each diagnostic (Dataset, DataArray or number) is reduced to a single
    float and written as a flat ``{name: value}`` mapping. NaN values are not
    valid JSON, so they are written as ``null`` (not filled or dropped).
    Optional metadata describing how the diagnostics were computed is written
    as-is under the key ``"attrs"``.

    Parameters
    ----------
    metrics : dict[str, Any]
        Dictionary mapping diagnostic names to scalar values.
    path : str
        The output file path.
    var : str | None, optional
        The variable name to extract from Dataset elements. Required if any
        element is a Dataset.
    attrs : dict[str, Any] | None, optional
        JSON-serializable metadata (e.g. the ensemble member evaluated), written
        under ``"attrs"``. Omitted from the file when None.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If a diagnostic is not a scalar (it still has dimensions), or if
        ``"attrs"`` is also the name of a diagnostic.
    """
    import json

    if attrs is not None and "attrs" in metrics:
        raise ValueError("'attrs' is reserved for metadata, not a diagnostic name.")

    values: dict[str, Any] = {
        name: _coerce_scalar_json_value(name, item, var)
        for name, item in metrics.items()
    }
    if attrs is not None:
        values["attrs"] = attrs

    Path(path).write_text(json.dumps(values, indent=2) + "\n")


def write_text(content: str, path: str) -> None:
    """
    Write a string content to a text file.

    Writes the specified text content into a file at the given path.
    If the file exists, it will be overwritten.

    Parameters
    ----------
    content : str
        The text content to be written.
    path : str
        The output file path.

    Returns
    -------
    None
    """
    with open(path, "w") as f:
        f.write(content)
