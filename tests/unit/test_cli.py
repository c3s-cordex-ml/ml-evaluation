# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import os
import pathlib
import numpy as np
import pandas as pd
import xarray as xr
import pytest
from click.testing import CliRunner, Result
from ml_evaluation.cli import _load_calday_threshold_pair, main
from ml_evaluation.evaluation import indices


@pytest.fixture
def temp_nc_files(tmp_path: pathlib.Path) -> tuple[str, str]:
    """
    Generate temporary NetCDF reference and prediction files for CLI tests.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.

    Returns
    -------
    tuple[str, str]
        Paths to reference and prediction NetCDF files.
    """
    times = pd.date_range("2026-01-01", periods=5, freq="D")
    lats = [45.0, 46.0]
    lons = [10.0, 11.0]

    # Generate reference data
    data_x0 = np.array(
        [
            [[295.0, 296.0], [297.0, 298.0]],
            [[301.0, 302.0], [303.0, 304.0]],
            [[298.0, 299.0], [300.0, 301.0]],
            [[305.0, 306.0], [307.0, 308.0]],
            [[296.0, 297.0], [298.0, 299.0]],
        ]
    )

    # Generate prediction data
    data_x1 = data_x0 + 0.5

    x0 = xr.Dataset(
        {"tasmax": (["time", "lat", "lon"], data_x0)},
        coords={"time": times, "lat": lats, "lon": lons},
    )
    x1 = xr.Dataset(
        {"tasmax": (["time", "lat", "lon"], data_x1)},
        coords={"time": times, "lat": lats, "lon": lons},
    )

    x0_path = tmp_path / "ref.nc"
    x1_path = tmp_path / "pred.nc"

    x0.to_netcdf(x0_path)
    x1.to_netcdf(x1_path)

    return str(x0_path), str(x1_path)


def test_cli_help() -> None:
    """
    Test that the CLI helper information prints correctly.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert (
        "Evaluation CLI for Machine Learning Regional Climate Models" in result.output
    )


def test_cli_use_dask_defaults_to_true() -> None:
    """Every subcommand with a ``--use-dask`` option uses Dask by default."""
    defaults = {
        name: param.default
        for name, command in main.commands.items()
        for param in command.params
        if param.name == "use_dask"
    }
    assert defaults
    assert all(default is True for default in defaults.values()), defaults


def test_cli_fast_workflow(
    temp_nc_files: tuple[str, str], tmp_path: pathlib.Path
) -> None:
    """
    Test the CLI fast-track workflow execution.

    Verifies that running the 'fast' command produces output Zarr stores.

    Parameters
    ----------
    temp_nc_files : tuple[str, str]
        Fixture providing paths to reference and prediction NetCDF files.
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.

    Returns
    -------
    None
    """
    x0, x1 = temp_nc_files
    output_prefix = str(tmp_path / "eval_out")

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "fast",
            "--use-dask",
            "False",
            "--x0",
            x0,
            "--x1",
            x1,
            "--var",
            "tasmax",
            "--output",
            output_prefix,
        ],
    )

    assert result.exit_code == 0
    assert "Running fast-track evaluation" in result.output

    # Check if files were created
    assert os.path.exists(f"{output_prefix}_metrics_fast_field.zarr")


@pytest.mark.parametrize(
    ("var", "expected_metrics"),
    [
        ("pr", {"rmse", "bias_mean", "ralsd", "bias_sdii", "bias_max1day", "lhd"}),
        (
            "tasmax",
            {"rmse", "bias_mean", "ralsd", "bias_max1day", "pss", "bias_annstd"},
        ),
    ],
)
def test_cli_benchmark_workflow(
    var: str, expected_metrics: set[str], tmp_path: pathlib.Path
) -> None:
    rng = np.random.default_rng(3)
    times = pd.date_range("2001-01-01", periods=730, freq="D")
    coords = {"time": times, "lat": [45.0, 46.0], "lon": [10.0, 11.0]}
    if var == "pr":
        target = rng.gamma(1.5, 2.0, size=(730, 2, 2))
        units = "mm/day"
    else:
        target = 295.0 + rng.normal(0.0, 3.0, size=(730, 2, 2))
        units = "K"

    reference = xr.Dataset(
        {var: (["time", "lat", "lon"], target, {"units": units})},
        coords=coords,
    )
    prediction_values = target * 1.1 + 0.1 if var == "pr" else target + 0.5
    prediction = xr.Dataset(
        {var: (["time", "lat", "lon"], prediction_values, {"units": units})},
        coords=coords,
    )
    x0_path = tmp_path / f"{var}_ref.nc"
    x1_path = tmp_path / f"{var}_pred.nc"
    reference.to_netcdf(x0_path)
    prediction.to_netcdf(x1_path)
    output_prefix = str(tmp_path / f"benchmark_{var}")

    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "--use-dask",
            "False",
            "--x0",
            str(x0_path),
            "--x1",
            str(x1_path),
            "--var",
            var,
            "--output",
            output_prefix,
        ],
    )

    assert result.exit_code == 0, result.output
    json_path = f"{output_prefix}_metrics_benchmark.json"
    assert os.path.exists(json_path)
    with open(json_path) as f:
        metrics = json.load(f)
    assert metrics.pop("attrs") == {"n_members": 1, "members": None}
    assert set(metrics) == expected_metrics
    assert all(v is not None and np.isfinite(v) for v in metrics.values())


@pytest.mark.parametrize("max_members", [1, 2, 5])
def test_cli_benchmark_ensemble(max_members: int, tmp_path: pathlib.Path) -> None:
    """A random subset of members gives scalars and is recorded."""
    rng = np.random.default_rng(4)
    n_members = 3
    times = pd.date_range("2001-01-01", periods=730, freq="D")
    coords = {"time": times, "lat": [45.0, 46.0], "lon": [10.0, 11.0]}
    target = 295.0 + rng.normal(0.0, 3.0, size=(730, 2, 2))
    members = target + rng.normal(0.5, 1.0, size=(n_members, 730, 2, 2))
    reference = xr.Dataset(
        {"tasmax": (["time", "lat", "lon"], target, {"units": "K"})}, coords=coords
    )
    prediction = xr.Dataset(
        {"tasmax": (["member", "time", "lat", "lon"], members, {"units": "K"})},
        coords=coords,
    )
    x0_path = tmp_path / "tasmax_ref.nc"
    x1_path = tmp_path / "tasmax_pred.nc"
    reference.to_netcdf(x0_path)
    prediction.to_netcdf(x1_path)
    output_prefix = str(tmp_path / "benchmark_tasmax")

    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "--use-dask",
            "False",
            "--x0",
            str(x0_path),
            "--x1",
            str(x1_path),
            "--var",
            "tasmax",
            "--output",
            output_prefix,
            "--max-members",
            str(max_members),
        ],
    )

    assert result.exit_code == 0, result.output
    with open(f"{output_prefix}_metrics_benchmark.json") as f:
        metrics = json.load(f)
    attrs = metrics.pop("attrs")
    assert set(attrs) == {"n_members", "members"}
    assert attrs["n_members"] == n_members
    assert len(attrs["members"]) == min(max_members, n_members)
    assert all(0 <= m < n_members for m in attrs["members"])
    assert set(metrics) == {
        "rmse",
        "bias_mean",
        "ralsd",
        "bias_max1day",
        "pss",
        "bias_annstd",
    }
    assert all(v is not None and np.isfinite(v) for v in metrics.values())


def _run_benchmark_members(
    tmp_path: pathlib.Path,
    members_offset_K: list[float],
    extra_args: list[str] | None = None,
    noise_K: float = 1.0,
) -> dict:
    """
    Run ``benchmark`` on a synthetic tasmax ensemble and return the JSON.

    Each member is the target plus a constant offset (K) plus Gaussian noise.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the input/output files.
    members_offset_K : list[float]
        Constant offset (K) of each member with respect to the target.
    extra_args : list[str] | None, optional
        Additional CLI arguments.
    noise_K : float, optional
        Standard deviation (K) of the member noise.

    Returns
    -------
    dict
        The metrics JSON content.
    """
    rng = np.random.default_rng(7)
    times = pd.date_range("2001-01-01", periods=730, freq="D")
    coords = {"time": times, "lat": [45.0, 46.0], "lon": [10.0, 11.0]}
    target = 295.0 + rng.normal(0.0, 3.0, size=(730, 2, 2))
    offsets = np.asarray(members_offset_K)[:, None, None, None]
    members = target + offsets
    if noise_K > 0:
        members = members + rng.normal(0.0, noise_K, size=members.shape)
    xr.Dataset(
        {"tasmax": (["time", "lat", "lon"], target, {"units": "K"})}, coords=coords
    ).to_netcdf(tmp_path / "ref.nc")
    xr.Dataset(
        {"tasmax": (["member", "time", "lat", "lon"], members, {"units": "K"})},
        coords=coords,
    ).to_netcdf(tmp_path / "pred.nc")
    output_prefix = str(tmp_path / "benchmark_tasmax")
    args = [
        "benchmark",
        "--use-dask",
        "False",
        "--x0",
        str(tmp_path / "ref.nc"),
        "--x1",
        str(tmp_path / "pred.nc"),
        "--var",
        "tasmax",
        "--output",
        output_prefix,
    ] + (extra_args or [])
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    with open(f"{output_prefix}_metrics_benchmark.json") as f:
        return json.load(f)


def test_cli_benchmark_member_protocol(tmp_path: pathlib.Path) -> None:
    """By default, a random subset of 5 members is used and recorded."""
    metrics = _run_benchmark_members(tmp_path, [0.5] * 7)
    attrs = metrics.pop("attrs")
    assert set(attrs) == {"n_members", "members"}
    assert attrs["n_members"] == 7
    subset = attrs["members"]
    assert len(subset) == 5 and subset == sorted(subset) and len(set(subset)) == 5
    assert all(0 <= m < 7 for m in subset)
    assert set(metrics) == {
        "rmse",
        "bias_mean",
        "ralsd",
        "bias_max1day",
        "pss",
        "bias_annstd",
    }
    assert all(v is not None and np.isfinite(v) for v in metrics.values())


def test_cli_benchmark_member_selection_reproducible(tmp_path: pathlib.Path) -> None:
    """Repeated runs select the same members; fewer members than the cap use all."""
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
    run_a = _run_benchmark_members(tmp_path / "a", [0.5] * 7)
    run_b = _run_benchmark_members(tmp_path / "b", [0.5] * 7)
    assert run_a == run_b
    run_c = _run_benchmark_members(tmp_path / "c", [0.5] * 3)
    assert run_c["attrs"]["members"] == [0, 1, 2]


def test_cli_benchmark_member_mean_before_abs(tmp_path: pathlib.Path) -> None:
    """
    Opposite member biases cancel: the member mean is taken before abs().

    Two members at +2 K and two at -2 K (no noise): the member-mean annual
    maximum equals the target one, so bias_max1day is 0 (and not 2 K, which
    would be the mean of the absolute per-member biases). The ensemble mean
    equals the target, so rmse and bias_mean are 0 too.
    """
    metrics = _run_benchmark_members(
        tmp_path, [2.0, 2.0, -2.0, -2.0], ["--max-members", "4"], noise_K=0.0
    )
    assert metrics["attrs"]["members"] == [0, 1, 2, 3]
    assert metrics["bias_max1day"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["bias_mean"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["rmse"] == pytest.approx(0.0, abs=1e-6)


@pytest.fixture
def temp_signal_nc_files(tmp_path: pathlib.Path) -> dict[str, str]:
    """
    Generate historical/future reference and prediction NetCDF files.

    Two disjoint 2-year daily windows (a "historical" and a "future" period) for
    a reference (RCM-truth) and a warmer, wetter model prediction, for both
    tasmax and pr. The prediction future warming exceeds the reference warming so
    the signal bias is non-zero. Returns a mapping of the four role paths.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.

    Returns
    -------
    dict[str, str]
        Paths keyed by ``x0_hist``, ``x0_fut``, ``x1_hist``, ``x1_fut``.
    """
    rng = np.random.default_rng(0)
    lats = [45.0, 46.0]
    lons = [10.0, 11.0]

    def make(start: str, n: int, warm: float, wet: float) -> xr.Dataset:
        times = pd.date_range(start, periods=n, freq="D")
        shape = (n, len(lats), len(lons))
        tasmax = 295.0 + warm + rng.normal(0.0, 3.0, shape)
        pr = np.abs(rng.gamma(1.0, wet, shape))
        return xr.Dataset(
            {
                "tasmax": (["time", "lat", "lon"], tasmax),
                "pr": (["time", "lat", "lon"], pr),
            },
            coords={"time": times, "lat": lats, "lon": lons},
        )

    n = 730  # two years of daily data per window
    files = {
        "x0_hist": make("1981-01-01", n, warm=0.0, wet=2.0),
        "x0_fut": make("2041-01-01", n, warm=2.0, wet=2.4),
        "x1_hist": make("1981-01-01", n, warm=0.3, wet=2.1),
        "x1_fut": make("2041-01-01", n, warm=3.0, wet=2.9),
    }
    paths = {}
    for role, ds in files.items():
        p = tmp_path / f"{role}.nc"
        ds.to_netcdf(p)
        paths[role] = str(p)
    return paths


@pytest.mark.parametrize(
    "var,keys",
    [
        ("tasmax", ["mean", "p01", "p99"]),
        ("pr", ["r01", "sdii", "rx1day"]),
    ],
)
def test_cli_signal_workflow(
    temp_signal_nc_files: dict[str, str],
    tmp_path: pathlib.Path,
    var: str,
    keys: list[str],
) -> None:
    """
    Test the CLI climate-change-signal workflow.

    Verifies the four signal Zarr stores are written with the expected
    diagnostic names and axes for both a temperature and a precip variable.

    Parameters
    ----------
    temp_signal_nc_files : dict[str, str]
        Fixture providing the four role NetCDF paths.
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.
    var : str
        Variable under test.
    keys : list[str]
        Expected index keys for this variable.

    Returns
    -------
    None
    """
    p = temp_signal_nc_files
    output_prefix = str(tmp_path / f"sig_{var}")

    # The command is source-agnostic: one hist/fut pair for a single source.
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "signal",
            "--use-dask",
            "False",
            "--hist",
            p["x0_hist"],
            "--fut",
            p["x0_fut"],
            "--var",
            var,
            "--output",
            output_prefix,
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Running climate-change-signal workflow" in result.output

    for suffix, axis in [
        ("field", "lat"),
        ("series", "year"),
        ("month", "month"),
        ("float", None),
    ]:
        store = f"{output_prefix}_metrics_signal_{suffix}.zarr"
        assert os.path.exists(store), store
        ds = xr.open_zarr(store)
        assert "value" in ds
        if axis is not None:
            assert axis in ds["value"].dims

    # Field store carries delta + reldelta per index -- and no cross-source bias.
    field = xr.open_zarr(f"{output_prefix}_metrics_signal_field.zarr")
    diagnostics = set(field["diagnostic"].values)
    for key in keys:
        assert f"delta_{key}_field" in diagnostics
        assert f"reldelta_{key}_field" in diagnostics
    assert not any("signalbias" in d for d in diagnostics)

    # Month store spans all 12 months and carries the same delta/reldelta signal.
    month = xr.open_zarr(f"{output_prefix}_metrics_signal_month.zarr")
    assert month.sizes["month"] == 12
    month_diags = set(month["diagnostic"].values)
    for key in keys:
        assert f"delta_{key}_month" in month_diags
        assert f"reldelta_{key}_month" in month_diags


def test_cli_slow_workflow(
    temp_nc_files: tuple[str, str], tmp_path: pathlib.Path
) -> None:
    """
    Test the CLI slow-track workflow execution.

    Verifies that running the 'slow' command produces output Zarr stores.

    Parameters
    ----------
    temp_nc_files : tuple[str, str]
        Fixture providing paths to reference and prediction NetCDF files.
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.

    Returns
    -------
    None
    """
    x0, x1 = temp_nc_files
    output_prefix = str(tmp_path / "eval_out")

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "slow",
            "--use-dask",
            "False",
            "--x0",
            x0,
            "--x1",
            x1,
            "--var",
            "tasmax",
            "--output",
            output_prefix,
        ],
    )

    assert result.exit_code == 0
    assert "Running slow-track evaluation" in result.output

    # Check if files were created
    assert os.path.exists(f"{output_prefix}_metrics_slow_field.zarr")


@pytest.fixture
def temp_multivar_nc_files(tmp_path: pathlib.Path) -> tuple[str, str]:
    """
    Generate temporary NetCDF files with two variables for multi-variate CLI tests.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.

    Returns
    -------
    tuple[str, str]
        Paths to reference and prediction NetCDF files.
    """
    times = pd.date_range("2026-01-01", periods=5, freq="D")
    lats = [45.0, 46.0]
    lons = [10.0, 11.0]

    data_v1 = np.random.rand(len(times), len(lats), len(lons))
    data_v2 = np.random.rand(len(times), len(lats), len(lons))

    x0 = xr.Dataset(
        {
            "tasmax": (["time", "lat", "lon"], data_v1),
            "tasmin": (["time", "lat", "lon"], data_v2),
        },
        coords={"time": times, "lat": lats, "lon": lons},
    )
    x1 = xr.Dataset(
        {
            "tasmax": (["time", "lat", "lon"], data_v1 + 0.1),
            "tasmin": (["time", "lat", "lon"], data_v2 + 0.1),
        },
        coords={"time": times, "lat": lats, "lon": lons},
    )

    x0_path = tmp_path / "ref_mv.nc"
    x1_path = tmp_path / "pred_mv.nc"

    x0.to_netcdf(x0_path)
    x1.to_netcdf(x1_path)

    return str(x0_path), str(x1_path)


def test_cli_fast_workflow_with_dask(
    temp_nc_files: tuple[str, str], tmp_path: pathlib.Path
) -> None:
    """
    Test the CLI fast-track workflow execution with Dask.

    Parameters
    ----------
    temp_nc_files : tuple[str, str]
        Fixture providing NetCDF reference and prediction files.
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    x0, x1 = temp_nc_files
    output_prefix = str(tmp_path / "eval_out_dask")

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "fast",
            "--x0",
            x0,
            "--x1",
            x1,
            "--var",
            "tasmax",
            "--output",
            output_prefix,
            "--use-dask",
            "True",
        ],
    )

    assert result.exit_code == 0
    assert "Using dask" in result.output
    assert os.path.exists(f"{output_prefix}_metrics_fast_field.zarr")


def test_cli_slow_workflow_with_dask(
    temp_nc_files: tuple[str, str], tmp_path: pathlib.Path
) -> None:
    """
    Test the CLI slow-track workflow execution with Dask.

    Parameters
    ----------
    temp_nc_files : tuple[str, str]
        Fixture providing NetCDF reference and prediction files.
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    x0, x1 = temp_nc_files
    output_prefix = str(tmp_path / "eval_out_slow_dask")

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "slow",
            "--x0",
            x0,
            "--x1",
            x1,
            "--var",
            "tasmax",
            "--output",
            output_prefix,
            "--use-dask",
            "True",
        ],
    )

    assert result.exit_code == 0
    assert "Using dask" in result.output
    assert os.path.exists(f"{output_prefix}_metrics_slow_field.zarr")


def test_cli_multivar_workflow(
    temp_multivar_nc_files: tuple[str, str], tmp_path: pathlib.Path
) -> None:
    """
    Test the CLI multi-variate workflow with and without Dask.

    Parameters
    ----------
    temp_multivar_nc_files : tuple[str, str]
        Fixture providing multi-variable reference and prediction NetCDF files.
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    x0, x1 = temp_multivar_nc_files
    output_prefix = str(tmp_path / "eval_out_mv")

    runner = CliRunner()
    # Test without Dask
    result = runner.invoke(
        main,
        [
            "multivar",
            "--use-dask",
            "False",
            "--x0",
            x0,
            "--x1",
            x1,
            "--var",
            "tasmax",
            "--var2",
            "tasmin",
            "--output",
            output_prefix,
        ],
    )
    assert result.exit_code == 0
    assert os.path.exists(f"{output_prefix}_metrics_mv_field.zarr")

    # Test with Dask
    output_prefix_dask = str(tmp_path / "eval_out_mv_dask")
    result_dask = runner.invoke(
        main,
        [
            "multivar",
            "--x0",
            x0,
            "--x1",
            x1,
            "--var",
            "tasmax",
            "--var2",
            "tasmin",
            "--output",
            output_prefix_dask,
            "--use-dask",
            "True",
        ],
    )
    assert result_dask.exit_code == 0
    assert "Using dask" in result_dask.output
    assert os.path.exists(f"{output_prefix_dask}_metrics_mv_field.zarr")


def test_cli_multivar_separate_var2_files(
    temp_multivar_nc_files: tuple[str, str], tmp_path: pathlib.Path
) -> None:
    """
    Test the CLI multi-variate workflow with var2 read from separate files.

    Results must match those from files containing both variables.

    Parameters
    ----------
    temp_multivar_nc_files : tuple[str, str]
        Fixture providing multi-variable reference and prediction NetCDF files.
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    x0, x1 = temp_multivar_nc_files
    paths = {}
    for name, path in (("x0", x0), ("x1", x1)):
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        paths[name] = str(tmp_path / f"{name}_var.nc")
        paths[f"{name}_var2"] = str(tmp_path / f"{name}_var2.nc")
        ds[["tasmax"]].to_netcdf(paths[name])
        ds[["tasmin"]].to_netcdf(paths[f"{name}_var2"])

    common = ["--var", "tasmax", "--var2", "tasmin"]
    runner = CliRunner()
    out_both = str(tmp_path / "mv_both")
    result = runner.invoke(
        main,
        [
            "multivar",
            "--use-dask",
            "False",
            "--x0",
            x0,
            "--x1",
            x1,
            *common,
            "--output",
            out_both,
        ],
    )
    assert result.exit_code == 0, result.output

    out_split = str(tmp_path / "mv_split")
    result = runner.invoke(
        main,
        [
            "multivar",
            "--use-dask",
            "False",
            "--x0",
            paths["x0"],
            "--x1",
            paths["x1"],
            "--x0-var2",
            paths["x0_var2"],
            "--x1-var2",
            paths["x1_var2"],
            *common,
            "--output",
            out_split,
        ],
    )
    assert result.exit_code == 0, result.output

    expected = xr.open_zarr(f"{out_both}_metrics_mv_field.zarr")
    actual = xr.open_zarr(f"{out_split}_metrics_mv_field.zarr")
    xr.testing.assert_allclose(actual, expected)


def test_cli_calendar_day_workflow(
    temp_nc_files: tuple[str, str], tmp_path: pathlib.Path
) -> None:
    """
    Test the CLI calendar day workflow (cdquantiles and cdextremes) with and without Dask.

    Parameters
    ----------
    temp_nc_files : tuple[str, str]
        Fixture providing reference and prediction NetCDF files.
    tmp_path : pathlib.Path
        Fixture providing a temporary directory.

    Returns
    -------
    None
    """
    x0, x1 = temp_nc_files
    thresh_dir = str(tmp_path / "thresh")
    os.makedirs(thresh_dir, exist_ok=True)
    output_prefix = str(tmp_path / "eval_out_cd")

    runner = CliRunner()
    # 1. Run cdquantiles with Dask
    result_q = runner.invoke(
        main,
        [
            "cdquantiles",
            "--x0",
            x0,
            "--var",
            "tasmax",
            "--output",
            thresh_dir,
            "--use-dask",
            "True",
        ],
    )
    assert result_q.exit_code == 0
    assert "Using dask" in result_q.output
    assert os.path.exists(os.path.join(thresh_dir, "quantile_var90p.nc"))
    assert os.path.exists(os.path.join(thresh_dir, "quantile_var10p.nc"))

    # 2. Run cdextremes with Dask
    result_e = runner.invoke(
        main,
        [
            "cdextremes",
            "--x0",
            x0,
            "--x1",
            x1,
            "--var",
            "tasmax",
            "--output",
            output_prefix,
            "--thresh-path-90p",
            os.path.join(thresh_dir, "quantile_var90p.nc"),
            "--thresh-path-10p",
            os.path.join(thresh_dir, "quantile_var10p.nc"),
            "--use-dask",
            "True",
        ],
    )
    assert result_e.exit_code == 0
    assert "Using dask" in result_e.output
    assert os.path.exists(f"{output_prefix}_metrics_cdextremes.zarr")


def _daily_calendar_nc(
    path: pathlib.Path, calendar: str, start: str, end: str, offset: float = 0.0
) -> str:
    """Write a small daily tasmax file on ``calendar`` and return its path."""
    times = xr.date_range(start, end, freq="D", calendar=calendar, use_cftime=True)
    rng = np.random.default_rng(3)
    data = 290.0 + 10.0 * rng.random((len(times), 2, 2)) + offset
    xr.Dataset(
        {"tasmax": (["time", "lat", "lon"], data)},
        coords={"time": times, "lat": [45.0, 46.0], "lon": [10.0, 11.0]},
    ).to_netcdf(path)
    return str(path)


def _threshold_nc(path: pathlib.Path) -> str:
    """Write a 366-day tasmax threshold that varies by day and return its path."""
    rng = np.random.default_rng(5)
    xr.Dataset(
        {"tasmax": (["dayofyear", "lat", "lon"], 294.0 + 2.0 * rng.random((366, 2, 2)))}
    ).assign_coords(
        dayofyear=np.arange(1, 367), lat=[45.0, 46.0], lon=[10.0, 11.0]
    ).to_netcdf(path)
    return str(path)


@pytest.mark.parametrize("calendar", ["standard", "noleap", "360_day"])
def test_calday_thresholds_stay_lazy_with_dask(
    tmp_path: pathlib.Path, calendar: str
) -> None:
    """
    With Dask, thresholds are not expanded to the time axis in memory.

    The event condition must match the NumPy one, and its graph must hold no
    array as large as the threshold expanded to every time step.
    """
    path = _threshold_nc(tmp_path / "thresh.nc")
    data_path = _daily_calendar_nc(
        tmp_path / "x.nc", calendar, "2001-01-01", "2004-12-30"
    )
    data = xr.open_dataset(data_path, chunks={"time": 200})

    conditions = {}
    for use_dask in (False, True):
        pair = _load_calday_threshold_pair(
            path, path, "tasmax", calendar, calendar, use_dask=use_dask
        )
        for threshold in pair:
            assert (threshold["tasmax"].chunks is not None) == use_dask
        conditions[use_dask] = indices._resolve_event_condition(
            data, "tasmax", pair[0], "gt"
        )

    xr.testing.assert_equal(conditions[True].compute(), conditions[False].compute())
    embedded = [
        value.nbytes
        for value in dict(conditions[True].__dask_graph__()).values()
        if isinstance(value, np.ndarray)
    ]
    assert max(embedded, default=0) < data["tasmax"].nbytes


def test_cli_cdextremes_same_with_and_without_dask(tmp_path: pathlib.Path) -> None:
    """cdextremes gives the same metrics whether or not Dask is used."""
    path = _threshold_nc(tmp_path / "thresh.nc")
    x0 = _daily_calendar_nc(tmp_path / "x0.nc", "noleap", "2001-01-01", "2002-12-31")
    x1 = _daily_calendar_nc(
        tmp_path / "x1.nc", "noleap", "2001-01-01", "2002-12-31", offset=1.0
    )
    results = {}
    for use_dask in ("True", "False"):
        output = str(tmp_path / f"dask_{use_dask}")
        args = ["cdextremes", "--x0", x0, "--x1", x1, "--var", "tasmax"]
        args += ["--thresh-path-90p", path, "--thresh-path-10p", path]
        args += ["--output", output, "--use-dask", use_dask]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        results[use_dask] = xr.open_zarr(f"{output}_metrics_cdextremes.zarr").load()
    xr.testing.assert_allclose(results["True"], results["False"])


def test_cli_cdextremes_converts_threshold_calendar(tmp_path: pathlib.Path) -> None:
    """
    Thresholds from standard-calendar data are converted for 360_day data.

    cdquantiles on "standard" data gives 366-day thresholds; cdextremes on
    "360_day" data converts them to 360 days instead of failing to look up
    (or misplacing) days of year.
    """
    std = _daily_calendar_nc(
        tmp_path / "std.nc", "standard", "2000-01-01", "2001-12-31"
    )
    x0 = _daily_calendar_nc(tmp_path / "x0.nc", "360_day", "2000-01-01", "2001-12-30")
    x1 = _daily_calendar_nc(
        tmp_path / "x1.nc", "360_day", "2000-01-01", "2001-12-30", offset=0.5
    )
    thresh_dir = str(tmp_path / "thresh")
    os.makedirs(thresh_dir, exist_ok=True)

    runner = CliRunner()
    result_q = runner.invoke(
        main,
        [
            "cdquantiles",
            "--use-dask",
            "False",
            "--x0",
            std,
            "--var",
            "tasmax",
            "--output",
            thresh_dir,
        ],
    )
    assert result_q.exit_code == 0, result_q.output
    with xr.open_dataset(os.path.join(thresh_dir, "quantile_var90p.nc")) as ds:
        assert ds.sizes["dayofyear"] == 366

    output_prefix = str(tmp_path / "eval_cal")
    result_e = runner.invoke(
        main,
        [
            "cdextremes",
            "--use-dask",
            "False",
            "--x0",
            x0,
            "--x1",
            x1,
            "--var",
            "tasmax",
            "--output",
            output_prefix,
            "--thresh-path-90p",
            os.path.join(thresh_dir, "quantile_var90p.nc"),
            "--thresh-path-10p",
            os.path.join(thresh_dir, "quantile_var10p.nc"),
        ],
    )
    assert result_e.exit_code == 0, result_e.output
    assert "'360_day' calendar" in result_e.output
    metrics = xr.open_zarr(f"{output_prefix}_metrics_cdextremes.zarr")
    assert len(metrics.data_vars) > 0


def _run_cdextremes_with_member_threshold(
    tmp_path: pathlib.Path,
    member_offsets: list[float],
    extra_args: list[str] | None = None,
) -> tuple[Result, str]:
    """
    Run cdextremes with a prediction threshold that has a member dimension.

    Member ``k`` of the prediction threshold is the pooled threshold plus
    ``member_offsets[k]``; ``extra_args`` are appended to the cdextremes
    command. Returns the result and the metrics store path.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    x0 = _daily_calendar_nc(tmp_path / "x0.nc", "noleap", "2000-01-01", "2001-12-31")
    x1 = _daily_calendar_nc(
        tmp_path / "x1.nc", "noleap", "2000-01-01", "2001-12-31", offset=0.5
    )
    thresh_dir = str(tmp_path / "thresh")
    os.makedirs(thresh_dir, exist_ok=True)
    runner = CliRunner()
    result_q = runner.invoke(
        main,
        [
            "cdquantiles",
            "--use-dask",
            "False",
            "--x0",
            x0,
            "--var",
            "tasmax",
            "--output",
            thresh_dir,
        ],
    )
    assert result_q.exit_code == 0, result_q.output

    pred_paths = {}
    for q in ("90p", "10p"):
        with xr.open_dataset(os.path.join(thresh_dir, f"quantile_var{q}.nc")) as ds:
            ds = ds.load()
        ds = xr.concat([ds + off for off in member_offsets], dim="member")
        pred_paths[q] = str(tmp_path / f"pred_quantile_var{q}.nc")
        ds.to_netcdf(pred_paths[q])

    output_prefix = str(tmp_path / "eval_mem")
    result = runner.invoke(
        main,
        [
            "cdextremes",
            "--use-dask",
            "False",
            "--x0",
            x0,
            "--x1",
            x1,
            "--var",
            "tasmax",
            "--output",
            output_prefix,
            "--thresh-path-90p",
            os.path.join(thresh_dir, "quantile_var90p.nc"),
            "--thresh-path-10p",
            os.path.join(thresh_dir, "quantile_var10p.nc"),
            "--thresh-path-pred-90p",
            pred_paths["90p"],
            "--thresh-path-pred-10p",
            pred_paths["10p"],
            *(extra_args or []),
        ],
    )
    return result, f"{output_prefix}_metrics_cdextremes.zarr"


def test_cli_cdextremes_uses_first_member_threshold(tmp_path: pathlib.Path) -> None:
    """
    A threshold file with several members is reduced to its first, with a warning.

    The second member is far off (+50 K), so the metrics only match those
    from a single-member file if the first member alone is used.
    """
    result, metrics_path = _run_cdextremes_with_member_threshold(
        tmp_path / "multi", [0.0, 50.0]
    )
    assert result.exit_code == 0, result.output
    assert "WARNING: threshold file" in result.output
    assert "pred_quantile_var90p.nc has more than one realisation" in result.output
    assert "Using the first member only" in result.output

    _, single_path = _run_cdextremes_with_member_threshold(tmp_path / "single", [0.0])
    actual = xr.open_zarr(metrics_path)
    assert "member" not in actual.dims
    xr.testing.assert_allclose(actual, xr.open_zarr(single_path))


def test_cli_cdextremes_member_num_selects_threshold_member(
    tmp_path: pathlib.Path,
) -> None:
    """
    --member-num picks the matching member of a per-member threshold file.

    Member 1 is offset by +50 K, so the metrics only match those from a
    single-member file with that offset if member 1 is used.
    """
    result, metrics_path = _run_cdextremes_with_member_threshold(
        tmp_path / "multi", [0.0, 50.0], ["--member-num", "1"]
    )
    assert result.exit_code == 0, result.output
    assert "using member 1 to match --member-num" in result.output
    assert "Using the first member only" not in result.output

    _, single_path = _run_cdextremes_with_member_threshold(tmp_path / "single", [50.0])
    actual = xr.open_zarr(metrics_path)
    assert "member" not in actual.dims
    xr.testing.assert_allclose(actual, xr.open_zarr(single_path))


@pytest.mark.parametrize("member_num", ["5", "-1"])
def test_cli_cdextremes_member_num_without_match_uses_first_member(
    tmp_path: pathlib.Path, member_num: str
) -> None:
    """A --member-num the threshold file has no member for falls back to the first."""
    result, metrics_path = _run_cdextremes_with_member_threshold(
        tmp_path / "multi", [0.0, 50.0], ["--member-num", member_num]
    )
    assert result.exit_code == 0, result.output
    assert "Using the first member only" in result.output
    if member_num == "5":
        assert "--member-num 5 has no matching threshold member" in result.output

    _, single_path = _run_cdextremes_with_member_threshold(tmp_path / "single", [0.0])
    xr.testing.assert_allclose(xr.open_zarr(metrics_path), xr.open_zarr(single_path))


def test_cli_cdextremes_drops_size1_member_threshold(tmp_path: pathlib.Path) -> None:
    """A threshold file with a single member is used as a single realisation."""
    result, metrics_path = _run_cdextremes_with_member_threshold(tmp_path, [0.0])
    assert result.exit_code == 0, result.output
    assert "Dropping size-1 dimensions ['member']" in result.output
    assert "more than one realisation" not in result.output
    metrics = xr.open_zarr(metrics_path)
    assert "member" not in metrics.dims


def test_cli_cdextremes_warns_nan_threshold_days(tmp_path: pathlib.Path) -> None:
    """
    Thresholds from one season warn when the data needs the other days.

    cdquantiles on June-August "standard" data gives a 366-day threshold that
    is NaN outside those months; cdextremes on whole-year data warns about
    them, but not when restricted to JJA.
    """
    jja = _daily_calendar_nc(
        tmp_path / "jja.nc", "standard", "2000-01-01", "2001-12-31"
    )
    with xr.open_dataset(jja) as ds:
        ds = ds.load()
    jja_path = tmp_path / "jja_only.nc"
    ds.sel(time=ds["time"].dt.season == "JJA").to_netcdf(jja_path)
    x0 = _daily_calendar_nc(tmp_path / "x0.nc", "standard", "2000-01-01", "2001-12-31")
    x1 = _daily_calendar_nc(
        tmp_path / "x1.nc", "standard", "2000-01-01", "2001-12-31", offset=0.5
    )
    thresh_dir = str(tmp_path / "thresh")
    os.makedirs(thresh_dir, exist_ok=True)

    runner = CliRunner()
    result_q = runner.invoke(
        main,
        [
            "cdquantiles",
            "--use-dask",
            "False",
            "--x0",
            str(jja_path),
            "--var",
            "tasmax",
            "--output",
            thresh_dir,
        ],
    )
    assert result_q.exit_code == 0, result_q.output
    for label in ("90p", "10p"):
        assert (
            f"WARNING: the {label} threshold is NaN over the whole grid on 274 "
            "days of year (dayofyear 1-152, 245-366)"
        ) in result_q.output

    def run(extra: list[str], name: str) -> str:
        result = runner.invoke(
            main,
            [
                "cdextremes",
                "--use-dask",
                "False",
                "--x0",
                x0,
                "--x1",
                x1,
                "--var",
                "tasmax",
                "--output",
                str(tmp_path / name),
                "--thresh-path-90p",
                os.path.join(thresh_dir, "quantile_var90p.nc"),
                "--thresh-path-10p",
                os.path.join(thresh_dir, "quantile_var10p.nc"),
                *extra,
            ],
        )
        assert result.exit_code == 0, result.output
        return result.output

    out = run([], "eval_ann")
    for label in ("target 90p", "pred 90p", "target 10p", "pred 10p"):
        assert f"WARNING: the {label} threshold is NaN over the whole grid" in out
    # Leap-year numbering: JJA is days 153-244, so 1-152 and 245-366 are NaN
    assert "dayofyear 1-152, 245-366" in out

    out_jja = run(["--season", "JJA"], "eval_jja")
    assert "NaN over the whole grid" not in out_jja


@pytest.mark.parametrize("use_dask", [False, True])
def test_cli_cdquantiles_warns_year_gaps(
    tmp_path: pathlib.Path, use_dask: bool
) -> None:
    """cdquantiles warns about days missing from one season of noleap data only."""
    full = _daily_calendar_nc(
        tmp_path / "full.nc", "noleap", "2000-01-01", "2001-12-31"
    )
    with xr.open_dataset(full) as ds:
        ds = ds.load()
    jja_path = tmp_path / "jja.nc"
    ds.sel(time=ds["time"].dt.season == "JJA").to_netcdf(jja_path)

    runner = CliRunner()
    dask_args = ["--use-dask", str(use_dask)]
    for x0, expect_warning in ((str(jja_path), True), (full, False)):
        thresh_dir = str(tmp_path / f"thresh_{expect_warning}")
        os.makedirs(thresh_dir, exist_ok=True)
        result = runner.invoke(
            main,
            ["cdquantiles", "--x0", x0, "--var", "tasmax", "--output", thresh_dir]
            + dask_args,
        )
        assert result.exit_code == 0, result.output
        warned = (
            "has no values for 273 days of year (dayofyear 1-151, 244-365)"
            in result.output
        )
        assert warned == expect_warning, result.output


def _pr_ds(values: np.ndarray, dims: tuple[str, ...]) -> xr.Dataset:
    """A small ``pr`` dataset on a 2x2 grid over 4 days (plus any extra dims)."""
    coords: dict[str, object] = {
        "time": pd.date_range("2026-01-01", periods=4, freq="D"),
        "lat": [45.0, 46.0],
        "lon": [10.0, 11.0],
    }
    return xr.Dataset(
        {"pr": (dims, values)}, coords={d: coords[d] for d in dims if d in coords}
    )


@pytest.mark.parametrize(
    ("x0_units", "x0_scale", "x1_units", "x1_scale", "x0_factor", "x1_factor"),
    [
        # unlabelled: inferred from magnitude, a flux is converted
        (None, 1e-5, None, 5.0, 86400.0, 1.0),
        (None, 5.0, None, 1e-5, 1.0, 86400.0),
        (None, 1e-5, None, 1e-5, 86400.0, 86400.0),
        (None, 5.0, None, 5.0, 1.0, 1.0),
        # labels are trusted, even when the magnitude disagrees
        ("kg m-2 s-1", 5.0, "mm/day", 5.0, 86400.0, 1.0),
        ("mm/day", 1e-5, "mm/day", 5.0, 1.0, 1.0),
        ("mm/day", 1e-5, "kg m-2 s-1", 1e-5, 1.0, 86400.0),
        # unrecognised label: inferred like a missing one
        ("kg m-2 s-1", 5.0, "furlongs", 5.0, 86400.0, 1.0),
        # all-dry x0 says nothing: assumed mm/day
        (None, 0.0, "kg m-2 s-1", 1e-5, 1.0, 86400.0),
    ],
)
def test_canonicalize_pair_pr_to_mm_per_day(
    x0_units: str | None,
    x0_scale: float,
    x1_units: str | None,
    x1_scale: float,
    x0_factor: float,
    x1_factor: float,
) -> None:
    """x0 and x1 alike end in mm/day, converted by label, else by magnitude."""
    from ml_evaluation.cli import _canonicalize_pair

    base = np.linspace(0.1, 1.0, 16).reshape(4, 2, 2)
    dims = ("time", "lat", "lon")
    x0 = _pr_ds(base * x0_scale, dims)
    x1 = _pr_ds(base * x1_scale, dims)
    for ds, units in ((x0, x0_units), (x1, x1_units)):
        if units is not None:
            ds["pr"].attrs["units"] = units

    x0_out, x1_out = _canonicalize_pair(x0, x1, ("pr",))

    np.testing.assert_allclose(x0_out["pr"].values, base * x0_scale * x0_factor)
    np.testing.assert_allclose(x1_out["pr"].values, base * x1_scale * x1_factor)
    assert x0_out["pr"].attrs["units"] == x1_out["pr"].attrs["units"] == "mm/day"


def test_canonicalize_pair_temperature_to_kelvin() -> None:
    """Temperature in degC becomes K; K is left alone; pr alongside is handled."""
    from ml_evaluation.cli import _canonicalize_pair

    base = np.linspace(0.1, 1.0, 16).reshape(4, 2, 2)
    dims = ("time", "lat", "lon")
    x0 = _pr_ds(base * 1e-5, dims).assign(tasmax=(dims, base * 30.0))
    x1 = _pr_ds(base * 5.0, dims).assign(tasmax=(dims, base * 30.0 + 273.15))
    x0["tasmax"].attrs["units"] = "degC"
    x1["tasmax"].attrs["units"] = "K"

    x0_out, x1_out = _canonicalize_pair(x0, x1, ("pr", "tasmax"))

    np.testing.assert_allclose(x0_out["tasmax"].values, base * 30.0 + 273.15)
    np.testing.assert_allclose(x1_out["tasmax"].values, base * 30.0 + 273.15)
    assert x0_out["tasmax"].attrs["units"] == x1_out["tasmax"].attrs["units"] == "K"
    np.testing.assert_allclose(x0_out["pr"].values, base * 1e-5 * 86400.0)
    np.testing.assert_allclose(x1_out["pr"].values, base * 5.0)


def test_canonicalize_pair_reads_data_once() -> None:
    """Both maxima come from one pass, not one scan per dataset."""
    import dask.array as dsa
    from ml_evaluation.cli import _canonicalize_pair

    calls: list[int] = []

    def _record(block: np.ndarray) -> np.ndarray:
        calls.append(1)
        return block

    def _lazy(values: np.ndarray) -> xr.Dataset:
        data = dsa.from_array(values, chunks=(2, 2, 2)).map_blocks(
            _record, meta=np.array((), dtype=float)
        )
        return _pr_ds(data, ("time", "lat", "lon"))

    base = np.linspace(0.1, 1.0, 16).reshape(4, 2, 2)
    x0, x1 = _lazy(base * 1e-5), _lazy(base * 5.0)

    _canonicalize_pair(x0, x1, ("pr",))

    assert len(calls) == 4  # 2 blocks per dataset, each read once


def test_canonicalize_pair_uses_selected_member(tmp_path: pathlib.Path) -> None:
    """Units are judged on the member evaluated, after alignment.

    A member in different units that is not evaluated must not change how the
    selected member is converted.
    """
    from ml_evaluation.cli import _load_and_prepare_univariate_pair

    base = np.linspace(0.1, 0.9, 16).reshape(4, 2, 2)
    x0 = _pr_ds(base * 1e-5, ("time", "lat", "lon"))
    # member 0 is a flux like x0; member 1 is in mm/day
    x1 = _pr_ds(
        np.stack([base * 1e-5, base * 5.0], axis=1), ("time", "member", "lat", "lon")
    )
    x0_path, x1_path = tmp_path / "x0.nc", tmp_path / "x1.nc"
    x0.to_netcdf(x0_path)
    x1.to_netcdf(x1_path)

    _, x1_ds, _, _, _, _ = _load_and_prepare_univariate_pair(
        str(x0_path), str(x1_path), "pr", member_num=0, use_dask=False
    )

    np.testing.assert_allclose(
        x1_ds["pr"].squeeze("member").values, base * 1e-5 * 86400.0
    )


@pytest.mark.parametrize(
    ("x0_units", "x0_scale", "x1_units", "x1_scale", "warned"),
    [
        # labels agree with the data: no warning
        ("kg m-2 s-1", 1e-5, "mm/day", 5.0, []),
        ("mm/day", 5.0, "mm day-1", 5.0, []),
        # x1 labelled mm/day but holds a flux
        ("kg m-2 s-1", 1e-5, "mm/day", 1e-5, ["x1"]),
        # x0 labelled as a flux but holds mm/day (spelling and case vary)
        ("KG/M2/S", 5.0, "mm/day", 5.0, ["x0"]),
        # both wrong
        ("mm/day", 1e-5, "kg m-2 s-1", 5.0, ["x0", "x1"]),
        # missing or unrecognised labels are not judged
        (None, 1e-5, "furlongs", 5.0, []),
    ],
)
def test_canonicalize_pair_warns_on_suspect_label(
    x0_units: str | None,
    x0_scale: float,
    x1_units: str | None,
    x1_scale: float,
    warned: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A units label that disagrees with the data's magnitude is reported."""
    from ml_evaluation.cli import _canonicalize_pair

    base = np.linspace(0.1, 1.0, 16).reshape(4, 2, 2)
    dims = ("time", "lat", "lon")
    x0 = _pr_ds(base * x0_scale, dims)
    x1 = _pr_ds(base * x1_scale, dims)
    for ds, units in ((x0, x0_units), (x1, x1_units)):
        if units is not None:
            ds["pr"].attrs["units"] = units

    _canonicalize_pair(x0, x1, ("pr",))

    out = capsys.readouterr().out.splitlines()
    lines = [line for line in out if "the units label may be wrong" in line]
    assert [line.split()[1] for line in lines] == warned


def test_canonicalize_pair_no_label_warning_for_dry_data(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """All-zero data says nothing about units, so no label is judged."""
    from ml_evaluation.cli import _canonicalize_pair

    dims = ("time", "lat", "lon")
    x0 = _pr_ds(np.zeros((4, 2, 2)), dims)
    x1 = _pr_ds(np.zeros((4, 2, 2)), dims)
    x0["pr"].attrs["units"] = "mm/day"
    x1["pr"].attrs["units"] = "mm/day"

    _canonicalize_pair(x0, x1, ("pr",))

    assert "label" not in capsys.readouterr().out


def test_unlabelled_flux_pair_evaluated_in_mm_per_day(tmp_path: pathlib.Path) -> None:
    """An unlabelled flux x0 is converted, so thresholds need no scaling."""
    from ml_evaluation.cli import _load_and_prepare_univariate_pair

    base = np.linspace(0.1, 0.9, 16).reshape(4, 2, 2)
    x0_path, x1_path = tmp_path / "x0.nc", tmp_path / "x1.nc"
    _pr_ds(base * 1e-5, ("time", "lat", "lon")).to_netcdf(x0_path)
    x1 = _pr_ds(base * 5.0, ("time", "lat", "lon"))
    x1["pr"].attrs["units"] = "mm/day"
    x1.to_netcdf(x1_path)

    x0_ds, x1_ds, _, _, scale, shift = _load_and_prepare_univariate_pair(
        str(x0_path), str(x1_path), "pr", member_num=None, use_dask=False
    )

    assert (scale, shift) == (1.0, 0.0)
    np.testing.assert_allclose(x0_ds["pr"].values, base * 1e-5 * 86400.0)
    np.testing.assert_allclose(x1_ds["pr"].values, base * 5.0)


@pytest.mark.parametrize(
    ("var", "units", "values", "expected", "expected_units"),
    [
        # older threshold files may be a flux or degC: converted by label
        ("pr", "kg m-2 s-1", [1e-5, 0.0], [0.864, 0.0], "mm/day"),
        ("tasmax", "degC", [10.0, 20.0], [283.15, 293.15], "K"),
        # unlabelled: taken as canonical, never judged by its (small) values
        ("pr", None, [0.2, 0.0], [0.2, 0.0], "mm/day"),
    ],
)
def test_canonicalize_threshold(
    var: str,
    units: str | None,
    values: list[float],
    expected: list[float],
    expected_units: str,
) -> None:
    from ml_evaluation.cli import _canonicalize_threshold

    ds = xr.Dataset({var: (["dayofyear"], np.array(values))})
    if units is not None:
        ds[var].attrs["units"] = units

    out = _canonicalize_threshold(ds, var, "thresh.nc")

    np.testing.assert_allclose(out[var].values, expected)
    assert out[var].attrs["units"] == expected_units
