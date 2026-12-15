# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pathlib
import pytest
import numpy as np
import xarray as xr
from ml_evaluation.io import load_dataset


def test_load_dataset_no_align(tmp_path: pathlib.Path) -> None:
    """
    Test loading a NetCDF dataset without calendar alignment.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    times = xr.date_range("2020-02-27", "2020-03-02", calendar="standard", freq="D")
    ds = xr.Dataset(
        {"temp": (["time"], np.arange(len(times), dtype=float))},
        coords={"time": times},
    )
    file_path = tmp_path / "test.nc"
    ds.to_netcdf(file_path)

    loaded = load_dataset(str(file_path), align_leap_days=None)
    xr.testing.assert_identical(ds, loaded)


def test_load_dataset_align_leap_days(tmp_path: pathlib.Path) -> None:
    """
    Test loading a NetCDF dataset with calendar alignment.

    Converts a no-leap calendar dataset containing leap years to a
    standard calendar by inserting and filling February 29th.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    # 2020 is a leap year, noleap calendar does not have Feb 29th
    times = xr.date_range("2020-02-27", "2020-03-02", calendar="noleap", freq="D")
    ds = xr.Dataset(
        {"temp": (["time"], np.arange(len(times), dtype=float))},
        coords={"time": times},
    )
    file_path = tmp_path / "noleap.nc"
    ds.to_netcdf(file_path)

    loaded = load_dataset(str(file_path), align_leap_days="fill")

    # The loaded dataset should now have a standard calendar with 5 timestamps (including Feb 29)
    assert len(loaded.time) == 5
    assert "2020-02-29" in loaded.time.dt.strftime("%Y-%m-%d").values

    # Temp value for Feb 29 should be forward-filled from Feb 28
    # Times index in noleap: 2020-02-27 (idx 0), 2020-02-28 (idx 1), 2020-03-01 (idx 2), 2020-03-02 (idx 3)
    # The temperature on Feb 28 is 1.0. So Feb 29 should also be 1.0.
    temp_values = loaded["temp"].values
    expected = np.array([0.0, 1.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(temp_values, expected)


def test_write_zarr(tmp_path: pathlib.Path) -> None:
    """
    Test saving a dataset using write_zarr function.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    ds = xr.Dataset(
        {"temp": (["time"], [1.0, 2.0])},
        coords={"time": [1, 2]},
    )
    file_path = tmp_path / "test.zarr"
    from ml_evaluation.io import write_zarr

    write_zarr(ds, str(file_path), mode="w")

    loaded = xr.open_zarr(str(file_path))
    xr.testing.assert_equal(ds, loaded)
    assert (tmp_path / "test.zarr.sig").is_file()
    assert loaded.attrs["Conventions"] == "CF-1.8"
    assert loaded.attrs["source"] == "ml-evaluation"
    assert "title" not in loaded.attrs
    assert "history" not in loaded.attrs


def test_write_diagnostics_dict(tmp_path: pathlib.Path) -> None:
    """
    Test preparing and saving a diagnostics dictionary using write_zarr and write_netcdf.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    lat = [45.0, 46.0]
    lon = [10.0, 11.0]

    # Create dummy datasets/dataarrays/scalars
    ds_item = xr.Dataset(
        {"tasmax": (["lat", "lon"], [[1.0, 2.0], [3.0, 4.0]])},
        coords={"lat": lat, "lon": lon},
    )
    da_item = xr.DataArray(
        [[0.5, 0.6], [0.7, 0.8]],
        coords={"lat": lat, "lon": lon},
        dims=["lat", "lon"],
    )
    scalar_item = 42.0

    diagnostics = {
        "mean_bias": ds_item,
        "rmsefld": da_item,
        "rmse": scalar_item,
    }

    from ml_evaluation.io import write_zarr, write_netcdf

    # Write to Zarr
    zarr_path = tmp_path / "metrics.zarr"
    write_zarr(diagnostics, str(zarr_path), mode="w", var="tasmax")

    ds_zarr = xr.open_zarr(str(zarr_path))
    assert "value" in ds_zarr
    assert set(ds_zarr["diagnostic"].values) == {"mean_bias", "rmsefld", "rmse"}
    assert float(ds_zarr["value"].sel(diagnostic="rmse", lat=45.0, lon=10.0)) == 42.0

    # Write to NetCDF
    nc_path = tmp_path / "metrics.nc"
    write_netcdf(diagnostics, str(nc_path), var="tasmax")

    ds_nc = xr.open_dataset(str(nc_path))
    assert "value" in ds_nc
    assert set(ds_nc["diagnostic"].values) == {"mean_bias", "rmsefld", "rmse"}
    assert (tmp_path / "metrics.zarr.sig").is_file()
    assert (tmp_path / "metrics.nc.sig").is_file()


def test_write_json(tmp_path: pathlib.Path) -> None:
    """write_json reduces Dataset/DataArray/float scalars to a flat JSON map."""
    import json
    import numpy as np
    import xarray as xr
    from ml_evaluation.io import write_json

    metrics = {
        "a": xr.Dataset({"pr": xr.DataArray(1.5)}),
        "b": xr.DataArray(2.5),
        "c": 3.5,
        "d": float("nan"),
    }
    path = tmp_path / "m.json"
    write_json(metrics, str(path), var="pr")
    assert json.loads(path.read_text()) == {"a": 1.5, "b": 2.5, "c": 3.5, "d": None}

    with pytest.raises(ValueError):
        write_json({"x": xr.DataArray(np.ones(3), dims="t")}, str(path))

    # metadata is written as-is under "attrs"
    write_json({"c": 3.5}, str(path), attrs={"member": 0, "n_members": 10})
    assert json.loads(path.read_text()) == {
        "c": 3.5,
        "attrs": {"member": 0, "n_members": 10},
    }
    with pytest.raises(ValueError):
        write_json({"attrs": 1.0}, str(path), attrs={"member": 0})


def _write_period(path: pathlib.Path, start: str, end: str) -> None:
    """Write a small daily NetCDF file (pr in mm/day) on a 2x2 grid."""
    times = xr.date_range(start, end, calendar="standard", freq="D")
    rng = np.random.default_rng(seed=42)
    ds = xr.Dataset(
        {"pr": (["time", "lat", "lon"], rng.random((len(times), 2, 2)))},
        coords={"time": times, "lat": [45.0, 46.0], "lon": [7.0, 8.0]},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)


def test_load_dataset_glob_combines_periods(tmp_path: pathlib.Path) -> None:
    """
    Test that a glob pattern loads and joins two separate periods along time.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    # Written in reverse order to check that files are ordered by time
    _write_period(tmp_path / "end_century" / "pr.nc", "2080-01-01", "2080-01-10")
    _write_period(tmp_path / "mid_century" / "pr.nc", "2041-01-01", "2041-01-10")
    _write_period(tmp_path / "historical" / "pr.nc", "1990-01-01", "1990-01-10")

    loaded = load_dataset(str(tmp_path / "*_century" / "pr.nc"))

    assert loaded.sizes["time"] == 20
    assert loaded.indexes["time"].is_monotonic_increasing
    assert loaded.time.dt.year.to_index().unique().tolist() == [2041, 2080]
    assert loaded.sizes["lat"] == 2 and loaded.sizes["lon"] == 2


def test_load_dataset_glob_no_match(tmp_path: pathlib.Path) -> None:
    """
    Test that a glob pattern matching no file raises FileNotFoundError.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    with pytest.raises(FileNotFoundError):
        load_dataset(str(tmp_path / "*.nc"))


def test_load_dataset_glob_overlap(tmp_path: pathlib.Path) -> None:
    """
    Test that overlapping periods matched by a glob pattern raise an error.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    _write_period(tmp_path / "a.nc", "2041-01-01", "2041-01-10")
    _write_period(tmp_path / "b.nc", "2041-01-05", "2041-01-15")

    with pytest.raises(ValueError):
        load_dataset(str(tmp_path / "*.nc"))


def test_load_dataset_glob_2d_spatial_coords(tmp_path: pathlib.Path) -> None:
    """
    Test that a glob pattern combines files whose x/y are 2D (no index).

    Some submissions store x/y as 2D copies of lon/lat. These cannot be
    combined with ``combine="by_coords"`` (it needs a 1D index for every
    dimension), which is why ``load_dataset`` uses ``combine="nested"``.
    This test guards against reverting that choice.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    lat2d = np.array([[45.0, 45.0], [46.0, 46.0]])
    lon2d = np.array([[7.0, 8.0], [7.0, 8.0]])
    rng = np.random.default_rng(seed=42)
    for folder, start in [("end_century", "2080-01-01"), ("mid_century", "2041-01-01")]:
        times = xr.date_range(start, periods=10, calendar="standard", freq="D")
        ds = xr.Dataset(
            {"pr": (["time", "y", "x"], rng.random((len(times), 2, 2)))},
            coords={
                "time": times,
                "y": (["y", "x"], lat2d),
                "x": (["y", "x"], lon2d),
            },
        )
        path = tmp_path / folder / "pr.nc"
        path.parent.mkdir(parents=True)
        ds.to_netcdf(path)

    loaded = load_dataset(str(tmp_path / "*_century" / "pr.nc"))

    assert loaded.sizes["time"] == 20
    assert loaded.indexes["time"].is_monotonic_increasing
    assert loaded["y"].dims == ("y", "x")
    np.testing.assert_array_equal(loaded["y"].values, lat2d)
