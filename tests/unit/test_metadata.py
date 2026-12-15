# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

from datetime import datetime
import pathlib
import tomllib

import numpy as np
import pytest
import xarray as xr

import ml_evaluation

from ml_evaluation.io import write_netcdf, write_zarr
from ml_evaluation.metadata import (
    MetricMetadata,
    apply_cf_metadata,
    build_global_attrs,
    get_metric_metadata,
)


@pytest.mark.parametrize(
    ("metric_name", "original_var", "expected_units"),
    [
        ("rmse", "tasmax", "K"),
        ("bias", "tasmax", "K"),
        ("ralsd", "tasmax", "1"),
        ("crps", "pr", "kg m-2 s-1"),
        ("bias_sdii_field", "pr", "mm day-1"),
        ("relbias_sdii_field", "pr", "1"),
        ("delta_rx1day_float", "pr", "kg m-2 s-1"),
        ("reldelta_rx1day_float", "pr", "1"),
        ("bs50p_field", "tasmax", "1"),
        ("se_ssrat_float", "tasmax", "1"),
        ("pss_float", "tasmax", "1"),
        ("lhd_float", "pr", "1"),
        ("bias_WSDI90p_field", "tasmax", "days"),
        ("targ_CSDI10p_field", "tasmin", "days"),
        ("sal_s_series", "pr", "1"),
        ("sfss_series", "pr", "1"),
        ("rmse", "uas", "m s-1"),
        ("bias", "vas", "m s-1"),
    ],
)
def test_get_metric_metadata_core_metrics(
    metric_name: str,
    original_var: str,
    expected_units: str,
) -> None:
    """
    Verify core metrics resolve standard_name, long_name, and units.

    Parameters
    ----------
    metric_name : str
        Name of the metric or diagnostic to resolve.
    original_var : str
        Climate variable context.
    expected_units : str
        Expected CF/UDUNITS unit string.

    Returns
    -------
    None
    """
    meta = get_metric_metadata(metric_name, original_var=original_var)
    assert isinstance(meta, MetricMetadata)
    assert meta.standard_name
    assert meta.long_name
    assert meta.units == expected_units


def test_package_version_matches_pyproject() -> None:
    """
    Verify ml_evaluation.__version__ matches the version declared in pyproject.toml.

    Returns
    -------
    None
    """
    pyproject_path = pathlib.Path(__file__).resolve().parents[2] / "pyproject.toml"
    with pyproject_path.open("rb") as f:
        data = tomllib.load(f)
    assert ml_evaluation.__version__ == str(data["project"]["version"])


def test_build_global_attrs() -> None:
    """
    Verify build_global_attrs produces CF-1.8 metadata without title or history.

    Returns
    -------
    None
    """
    attrs = build_global_attrs()
    assert attrs["Conventions"] == "CF-1.8"
    assert attrs["source"] == "ml-evaluation"
    assert attrs["version"] == ml_evaluation.__version__
    assert "creation_date" in attrs
    datetime.strptime(attrs["creation_date"], "%Y-%m-%dT%H:%M:%SZ")
    assert "title" not in attrs
    assert "history" not in attrs


def test_apply_cf_metadata_dataset_and_coords() -> None:
    """
    Verify apply_cf_metadata annotates variables, completes coords, and preserves existing attrs.

    Returns
    -------
    None
    """
    times = xr.date_range("2025-01-01", periods=2, freq="D")
    ds = xr.Dataset(
        {
            "rmse": (["time", "latitude", "longitude"], np.ones((2, 2, 2))),
        },
        coords={
            "time": ("time", times, {"long_name": "Custom Time"}),
            "latitude": ("latitude", [45.0, 46.0], {"units": "degrees_north"}),
            "longitude": ("longitude", [10.0, 11.0]),
        },
    )

    annotated = apply_cf_metadata(ds, original_var="tasmax")

    assert annotated.attrs["Conventions"] == "CF-1.8"
    assert annotated.attrs["source"] == "ml-evaluation"
    assert annotated.attrs["version"] == ml_evaluation.__version__
    assert "creation_date" in annotated.attrs
    assert "title" not in annotated.attrs
    assert "history" not in annotated.attrs

    assert annotated["rmse"].attrs["standard_name"] == "root_mean_square_error"
    assert "Root Mean Square Error" in annotated["rmse"].attrs["long_name"]
    assert annotated["rmse"].attrs["units"] == "K"

    # Pre-existing coordinate attributes are preserved while missing ones are completed.
    assert annotated.coords["time"].attrs["long_name"] == "Custom Time"
    assert annotated.coords["time"].attrs["standard_name"] == "time"
    assert annotated.coords["latitude"].attrs["units"] == "degrees_north"
    assert annotated.coords["latitude"].attrs["standard_name"] == "latitude"
    assert annotated.coords["longitude"].attrs["standard_name"] == "longitude"
    assert annotated.coords["longitude"].attrs["units"] == "degrees_east"

    # Original dataset is not mutated in-place.
    assert "Conventions" not in ds.attrs
    assert "units" not in ds["rmse"].attrs


def test_apply_cf_metadata_consolidated_scalar_diagnostics(
    tmp_path: pathlib.Path,
) -> None:
    """
    Verify consolidated *_float scalar diagnostics receive clear units and long_name.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory fixture.

    Returns
    -------
    None
    """
    scalar_bundle = {
        "rmse_float": 0.45,
        "ralsd_float": 0.12,
    }
    zarr_path = tmp_path / "metrics_fast_float.zarr"
    write_zarr(scalar_bundle, str(zarr_path), mode="w", var="tasmax")

    loaded = xr.open_zarr(str(zarr_path))
    assert loaded.attrs["Conventions"] == "CF-1.8"
    assert loaded.attrs["version"] == ml_evaluation.__version__
    assert "title" not in loaded.attrs
    assert "history" not in loaded.attrs
    assert "long_name" in loaded["value"].attrs
    assert "units" in loaded["value"].attrs
    assert "diagnostic_units" in loaded["value"].attrs
    assert "K" in loaded["value"].attrs["diagnostic_units"]


def test_write_netcdf_dask_preserves_coords_and_cf_attrs(
    tmp_path: pathlib.Path,
) -> None:
    """
    Verify write_netcdf with Dask-backed datasets preserves coordinate attrs and adds CF metadata.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory fixture.

    Returns
    -------
    None
    """
    ds = xr.Dataset(
        {"tasmax": (["lat", "lon"], np.full((2, 2), 295.0))},
        coords={
            "lat": ("lat", [45.0, 46.0], {"custom_coord_attr": "keep_me"}),
            "lon": ("lon", [10.0, 11.0]),
        },
    ).chunk({"lat": 1, "lon": 1})

    nc_path = tmp_path / "out.nc"
    write_netcdf(ds, str(nc_path), var="tasmax")

    loaded = xr.open_dataset(str(nc_path))
    assert loaded.attrs["Conventions"] == "CF-1.8"
    assert loaded.attrs["version"] == ml_evaluation.__version__
    assert "title" not in loaded.attrs
    assert "history" not in loaded.attrs
    assert loaded.coords["lat"].attrs["custom_coord_attr"] == "keep_me"
    assert loaded.coords["lat"].attrs["standard_name"] == "latitude"
    assert loaded["tasmax"].attrs["standard_name"] == "air_temperature"
    assert loaded["tasmax"].attrs["units"] == "K"
