# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pathlib
import warnings
import pytest
import numpy as np
import xarray as xr
from ml_evaluation.io import load_dataset


def test_load_dataset_no_align(tmp_path: pathlib.Path) -> None:
    """
    Test loading a NetCDF dataset round-trips it unchanged.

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

    loaded = load_dataset(str(file_path))
    xr.testing.assert_identical(ds, loaded)


def test_load_dataset_keeps_calendar(tmp_path: pathlib.Path) -> None:
    """Loading leaves a no-leap calendar as it is: no 29 February is added."""
    times = xr.date_range("2020-02-27", "2020-03-02", calendar="noleap", freq="D")
    ds = xr.Dataset(
        {"temp": (["time"], np.arange(len(times), dtype=float))},
        coords={"time": times},
    )
    file_path = tmp_path / "noleap.nc"
    ds.to_netcdf(file_path)

    loaded = load_dataset(str(file_path))

    assert loaded.time.dt.calendar == "noleap"
    assert loaded.sizes["time"] == 4


def test_load_dataset_relabels_missing_leap_days(tmp_path: pathlib.Path) -> None:
    """A "standard" file whose 29 February was removed loads as noleap."""
    times = xr.date_range("2020-02-27", "2020-03-02", freq="D", use_cftime=False)
    times = times[~((times.month == 2) & (times.day == 29))]
    ds = xr.Dataset(
        {"temp": (["time"], np.arange(len(times), dtype=float))},
        coords={"time": times},
    )
    file_path = tmp_path / "no_feb29.nc"
    ds.to_netcdf(file_path)

    loaded = load_dataset(str(file_path))

    assert loaded.time.dt.calendar == "noleap"
    np.testing.assert_array_equal(loaded.temp.values, ds.temp.values)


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


def _counted_field(calls: list[tuple[int, ...]]) -> xr.DataArray:
    """A lazy (time, lat, lon) field that records each block it computes."""
    import dask.array as dsa

    def _record(block: np.ndarray) -> np.ndarray:
        calls.append(block.shape)
        return block

    data = dsa.from_array(
        np.arange(6 * 4 * 4, dtype=float).reshape(6, 4, 4), chunks=(2, 4, 4)
    ).map_blocks(_record, meta=np.array((), dtype=float))
    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={"lat": [1.0, 2.0, 3.0, 4.0], "lon": [5.0, 6.0, 7.0, 8.0]},
    )


def test_write_zarr_many_computes_shared_work_once(tmp_path: pathlib.Path) -> None:
    """Stores derived from the same lazy input read it once, not once per store."""
    from ml_evaluation.io import write_zarr_many

    calls: list[tuple[int, ...]] = []
    field = _counted_field(calls)
    path_a = str(tmp_path / "a.zarr")
    path_b = str(tmp_path / "b.zarr")

    write_zarr_many(
        {
            path_a: {"mean_field": field.mean("time"), "max_field": field.max("time")},
            path_b: {"std_field": field.std("time")},
        },
        mode="w",
        var="tas",
    )

    assert len(calls) == 3  # the 3 time blocks, each computed once
    expected = field.values  # computing again here is not counted below
    a = xr.open_zarr(path_a)["value"]
    b = xr.open_zarr(path_b)["value"]
    np.testing.assert_allclose(a.sel(diagnostic="mean_field"), expected.mean(0))
    np.testing.assert_allclose(a.sel(diagnostic="max_field"), expected.max(0))
    np.testing.assert_allclose(b.sel(diagnostic="std_field"), expected.std(0))
    assert (tmp_path / "a.zarr.sig").is_file()
    assert (tmp_path / "b.zarr.sig").is_file()


def test_write_zarr_streams_irregular_dask_chunks(tmp_path: pathlib.Path) -> None:
    """Dask data with irregular chunks are written without loading them first."""
    from ml_evaluation.io import write_zarr

    calls: list[tuple[int, ...]] = []
    field = _counted_field(calls).chunk({"time": (1, 3, 2)})
    expected = field.values

    # A diagnostics bundle: "value" is rechunked to the Zarr encoding chunks
    bundle_path = tmp_path / "bundle.zarr"
    write_zarr({"tas_series": field}, str(bundle_path), mode="w", var="tas")
    np.testing.assert_allclose(
        xr.open_zarr(str(bundle_path))["value"].sel(diagnostic="tas_series"),
        expected,
    )

    # A plain Dataset: its Dask variables get regular chunks
    plain_path = tmp_path / "plain.zarr"
    write_zarr(xr.Dataset({"tas": field}), str(plain_path), mode="w")
    np.testing.assert_allclose(xr.open_zarr(str(plain_path))["tas"], expected)


def test_write_json_computes_shared_work_once(tmp_path: pathlib.Path) -> None:
    """Scalars derived from the same lazy input read it once, not once each."""
    import json
    from ml_evaluation.io import write_json

    calls: list[tuple[int, ...]] = []
    field = _counted_field(calls)
    path = tmp_path / "m.json"

    write_json({"mean": field.mean(), "max": field.max()}, str(path))

    assert len(calls) == 3
    assert json.loads(path.read_text()) == {"mean": 47.5, "max": 95.0}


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


def _write_daily(path: pathlib.Path, start: str, end: str, calendar: str) -> None:
    """Write a daily ``tas`` series from ``start`` to ``end`` in ``calendar``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    times = xr.date_range(start, end, freq="D", calendar=calendar, use_cftime=True)
    xr.Dataset(
        {"tas": (["time"], np.zeros(len(times)))}, coords={"time": times}
    ).to_netcdf(path)


@pytest.mark.parametrize(
    ("calendar", "end"),
    [("standard", "2081-12-31"), ("noleap", "2081-12-31"), ("360_day", "2081-12-30")],
)
def test_load_dataset_whole_years_no_warning(
    tmp_path: pathlib.Path, calendar: str, end: str
) -> None:
    """Whole calendar years, in any calendar, raise no incomplete-year warning."""
    _write_daily(tmp_path / "tas.nc", "2080-01-01", end, calendar)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_dataset(str(tmp_path / "tas.nc"))


@pytest.mark.parametrize("calendar", ["standard", "360_day"])
def test_load_dataset_warns_incomplete_years(
    tmp_path: pathlib.Path, calendar: str
) -> None:
    """A series ending before the end of its last year is reported."""
    _write_daily(tmp_path / "tas.nc", "2080-01-01", "2099-11-30", calendar)

    with pytest.warns(UserWarning, match="incomplete calendar years") as record:
        load_dataset(str(tmp_path / "tas.nc"))

    message = str(record[0].message)
    assert "2099 (2099-01-01 to 2099-11-30)" in message
    assert "2080 (" not in message


def test_load_dataset_warns_incomplete_first_year(tmp_path: pathlib.Path) -> None:
    """A series starting after 1 January is reported for its first year."""
    _write_daily(tmp_path / "tas.nc", "2080-03-01", "2081-12-31", "standard")

    with pytest.warns(UserWarning, match=r"2080 \(2080-03-01 to 2080-12-31\)"):
        load_dataset(str(tmp_path / "tas.nc"))


def test_load_dataset_glob_whole_year_periods_no_warning(
    tmp_path: pathlib.Path,
) -> None:
    """Separate periods of whole years combined by a glob raise no warning."""
    _write_daily(tmp_path / "a" / "tas.nc", "2041-01-01", "2041-12-31", "noleap")
    _write_daily(tmp_path / "b" / "tas.nc", "2080-01-01", "2080-12-31", "noleap")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_dataset(str(tmp_path / "*" / "tas.nc"))


@pytest.mark.parametrize("chunks", [None, "auto"])
def test_load_dataset_glob_dask_only_with_chunks(
    tmp_path: pathlib.Path, chunks: str | None
) -> None:
    """A glob pattern gives Dask arrays only when chunks are requested."""
    _write_period(tmp_path / "a.nc", "2041-01-01", "2041-01-10")
    _write_period(tmp_path / "b.nc", "2080-01-01", "2080-01-10")

    loaded = load_dataset(str(tmp_path / "*.nc"), chunks=chunks)

    assert loaded.sizes["time"] == 20
    assert (loaded["pr"].chunks is not None) == (chunks is not None)
