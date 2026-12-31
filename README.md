# Evaluating machine-learning-based climate downscaling models

This module packages a set of evaluation indices, diagnostics and visualisation tools for assessing Machine Learning-based regional climate downscaling models. It expands on the [CORDEX-ML-Bench](https://github.com/WCRP-CORDEX/ml-benchmark/tree/main/evaluation) validation functions and could be used for further CORDEX benchmarking activities.

## Project Structure

This repository is structured as a standard Python package with self-contained environments managed by Pixi or Conda:

- `ml_evaluation/` - Core package containing the Python source code:
  - `chunking.py` - Optimisation of chunks if Dask parallel processing approach is used.
  - `cli.py` - Command-line interface definitions and logic using `click`.
  - `io.py` - Dataset loading and Zarr/NetCDF/JSON-writing utilities (with automatic `.sig` generation for Zarr/NetCDF outputs), plus default Dask cluster parameters.
  - `metadata.py` - CF-1.8 metadata catalog and attribute injection (`apply_cf_metadata`) for variables, coordinates, and derived diagnostics.
  - `signature.py` - Deterministic streaming `HMAC-SHA256` signing (`sign_artifact`) and verification (`verify_artifact_signature`) for generated Zarr stores and NetCDF files.
  - `transformations.py` - Dimension alignment and threshold/unit conversion helpers shared across CLI workflows, including `canonicalize_units` (e.g. pr to mm/day, temperature to K, psl to Pa).
  - `evaluation/` - Core and extended evaluation indices and diagnostics.
    - `indices.py` - Standard evaluation indices (e.g., mean, quantiles, extremes, spells, wet/dry day frequency).
    - `diagnostics.py` - Standard performance diagnostics comparing predictions and reference data (e.g., bias, RMSE, correlation, PSD/RALSD, temporal PSD/coherence, PDF distances, CRPS, Brier score, SAL, SFSS).
    - `signal.py` - Climate-change-signal computation helpers (`compute_signal`, `snap_grid`) comparing future and historical periods.
    - `utils.py` - Additional functions used by `diagnostics.py` and `indices.py`.
  - `viz/` - Visualisation tools for scorecards, time series, spatial maps, PDFs, and domains (see [ml_evaluation/viz/README.md](ml_evaluation/viz/README.md)).
- `notebooks/` - Tutorial notebooks and example figures (e.g., CORDEX-BENCH Alps case study).
- `environment.yaml` - Legacy Conda environment description.
- `tests/` - Unit tests for testing the CLI, diagnostics, and indices.
- `docs/` - Documentation source, including the `credits.md` page (support, contributors and third-party credits).
- `Dockerfile` - Docker configuration to containerize the evaluation environment and CLI.
- `pixi.toml` - Project configuration file for Pixi, specifying Conda and PyPI dependencies, build platforms, and developer tasks.
- `pixi.lock` - Lockfile storing the exact versions and hashes of resolved dependencies, ensuring a reproducible environment.
- `pyproject.toml` - Standard Python packaging metadata, defining dependencies, metadata, and the `ml-eval` CLI entry point.
- `.pre-commit-config.yaml` - Configuration for QA/linting hooks executed before commits.
- `LICENSE` - MIT License covering the project's own code.
- `NOTICE` - Project copyright and third-party attributions.
- `THIRD_PARTY_NOTICES.md` - Third-party functions used, their sources, and the full copyright notices and licence texts.
- `CONTRIBUTORS` - List of contributors, based on git history.

______________________________________________________________________

## Evaluation Framework

### Indices vs. Diagnostics

- **Indices** quantify particular characteristics or properties of a single simulation `x`, for example, the mean, specific quantiles, or extremes. These indices are always calculated for an individual simulation and often form the foundation for various diagnostics.
- **Diagnostics** compare two simulations, `x0` and `x1`, which correspond to the ground-truth (reference) data and the model predictions, respectively. These diagnostics are designed to evaluate different aspects of model performance. For example, to assess how well a model captures warm extremes, one might use the bias of the TXx index. Some diagnostics rely on specific indices, while others, such as RMSE, PSD, or the Wasserstein distance, do not depend on them.

### Indices Table

Initial list of metrics to validate RCM emulators (adapted from Kendon et al., 2025):

| Category | Index | Input Timescale | Variables | Output Timescale | Performance Diagnostic | Scoreboard Summary |
|-------|-------|-------|-------|-------|-------|-------|
| **Basic performance** | Raw output. | sub-daily, daily | All | as input | Mean Bias, RMSE, Corr over time (F) | Spatial mean |
|  |  |  |  |  | ***QQ plots*** |  |
|   | Wet/dry day frequency | daily | precip | Freq per year or season | Mean Bias, RMSE, Corr over time (F) | Spatial mean |
| **Extremes** | Percentiles (e.g. 95th, 99th) | daily, sub-daily | All | Annual/Seasonal | Bias of single fields (F) | Spatial mean |
|   | Max (min) values | daily | All | Max per year or season | Mean Bias, RMSE, Corr over time (F) | Spatial mean |
|   | Frequency of threshold exceedance | daily | All | Freq per year or season | Mean Bias, RMSE, Corr over time (F) | Spatial mean |
|   |  |  |  |  | ***Fractional Skill Score*** |  |
| **Spatial coherence** | Radially averaged power | daily, sub-daily | All |  |  |  |
| **Temporal coherence** | Autocorrelation | daily | All | Annual/Seasonal | Bias of single fields (F) | Spatial mean |
|   | Wet/dry, hot/cold spell length: max | daily | precip, temp | Max per year or season | Mean Bias, RMSE, Corr over time (F) | Spatial mean |
|   | Power spectral density | daily | All | Annual/Seasonal | PSD plots |  |
|   | ***Diurnal cycle (amplitude, phase)*** | sub-daily | precip, temp |  |  |  |
|   | ***Joint distribution characteristics*** | sub-daily | All |  | ***Wasserstein Distance (2D)*** |  |
| **Multivariate coherence** | Multivariate correlation | daily | temp-precip | Annual/Seasonal | Bias of single fields (F) | Spatial mean |
|  | ***Probability of joint exceedances*** | daily | temp-precip | Annual/Seasonal | Bias of single fields (F) | Spatial mean |
|  | ***Joint distribution*** | daily | temp-precip | Annual/Seasonal | ***Wasserstein Distance (2D)*** |  |
| **Climate change** | ***Long-term trends*** | daily | All | Annual/Seasonal | Bias of single fields (F) | Spatial mean |
| **Case studies** | ***Event based (compound extremes)*** | daily | heat+drought |  |  |  |
| **Object-Oriented** | ***Raw output + object algorithm*** | daily | precip, temp |  | ***SAL Score*** |  |
| **Explainability** | ***Integrated gradients*** | daily | All |  |  |  |

______________________________________________________________________

## Setup & Installation

You can set up and run this project using either **Conda** or **Pixi** (requires Python `>=3.13`).

### Option A: Setup with Conda

To set up the development environment using Conda:

1. Create a conda environment from the provided environment file:
   ```bash
   conda env create -f environment.yaml
   ```
1. Activate the environment:
   ```bash
   conda activate ml-evaluation
   ```
1. Install the package in editable mode:
   ```bash
   pip install -e .
   ```

### Option B: Setup with Pixi

[Pixi](https://pixi.sh) is a modern, fast package management tool built on top of the Conda ecosystem. It automatically manages dependencies (both Conda-forge and PyPI packages), system environments, and development tasks in a reproducible and self-contained manner.

#### 1. Installing Pixi

If you do not have Pixi installed, you can install it using one of the following methods:

**macOS / Linux:**

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

After installation, restart your terminal or source your shell configuration file (e.g., `source ~/.bashrc` or `source ~/.zshrc`) to make the `pixi` command available in your PATH.

#### 2. Installing Project Dependencies (`pixi install`)

To install the project dependencies, run the following command in the root of the repository:

```bash
pixi install
```

**What does `pixi install` do?**

- It reads the dependency specifications in `pixi.toml`.
- It resolves and downloads all required packages (both Conda and PyPI) for your platform.
- It creates a local, self-contained environment under the `.pixi/` directory in the root of the repository.
- Unlike global or user-wide conda installations, the environment is isolated to this directory, preventing conflicts with other projects.

#### 3. Understanding the Lockfile (`pixi.lock`)

The `pixi.lock` file is an automatically managed lockfile that records the exact versions, build configurations, and cryptographic hashes of all resolved packages (including transitive dependencies) for all supported platforms.

**Why is it important?**

- **Reproducibility:** It ensures that every developer, CI/CD runner, or Docker container running `pixi install` will build the exact same environment down to the binary level.
- **Consistency:** It eliminates the "works on my machine" class of bugs caused by silent package updates.
- **Speed:** Since dependencies are already resolved in the lockfile, installation is extremely fast.

*Note: You should always commit changes to `pixi.lock` to version control when modifying dependencies in `pixi.toml`.*

#### 4. Running Tasks and Entering the Environment

Pixi allows you to run commands and development tasks directly within the environment without manually activating it, or you can enter an interactive shell.

**Running tasks directly:**

```bash
# Run type checking using the dev environment
pixi run -e dev type-check

# Run unit tests
pixi run -e dev unit-tests
```

**Entering the environment shell:**

```bash
# Start a shell with the development environment activated
pixi shell -e dev
```

______________________________________________________________________

## Command Line Interface (CLI)

The repository provides a `ml-eval` CLI executable through `click`. It supports several workflows that partition the diagnostics for ease of computation as summarised below. The diagnostics are applied to input NetCDF datasets (ground truth and prediction) that are assumed to contain a number of different variables. Most workflows write consolidated Zarr stores annotated with CF-1.8 metadata (`Conventions = "CF-1.8"`), with `benchmark` writing a JSON file and `cdquantiles` writing NetCDF threshold files.

Every workflow first converts the data to common units:

| Variable | Description | Unit used | Converted from |
|-------|-------|-------|-------|
| `pr` | Precipitation | mm/day | kg m-2 s-1, mm/s |
| `tas` | Mean temperature | K | degC |
| `tasmax` | Maximum temperature | K | degC |
| `tasmin` | Minimum temperature | K | degC |
| `psl` | Sea level pressure | Pa | hPa, mbar, kPa |
| `hurs` | Relative humidity | % | 0-1 fraction |
| `rsds` | Downwelling shortwave radiation | W m-2 | J m-2, MJ m-2 (daily totals) |
| `rlds` | Downwelling longwave radiation | W m-2 | J m-2, MJ m-2 (daily totals) |
| `uas` | Eastward wind | m s-1 | km/h, knots |
| `vas` | Northward wind | m s-1 | km/h, knots |
| `sfcWind` | Wind speed | m s-1 | km/h, knots |

Precipitation labelled `mm` is taken as a daily total. Any other variable is left as it is, unless it is labelled in degC, in which case it is converted to K. Metrics and threshold files are based on these units, though some metrics have their own (for example, relative biases and correlations have none). Sea level pressure metrics are stored in Pa, but the map and histogram plots in `ml_evaluation.viz` show them in hPa.

The `units` attribute decides the conversion. If a recognised label does not seem to match the values (for example a precipitation flux label on values above 1), a warning is printed, but the label is still used. A missing or unrecognised label is inferred from the values, also with a warning; wind units cannot be inferred this way, so m s-1 is assumed. Threshold files are converted by their label only.

### 1. Fast-Track Workflow (`fast`)

Computes **RMSE**, spatial **PSD/RALSD**, temporal **PSD/TLSD** (including normalised versions), and **Bias** for various indices, comparing predictions `x1` against reference `x0`.

General: mean, P01, P99, daily std, lag-1 day auto-correlation, and average annual extrema (`max1day`, `min1day`).

Precipitation specific: SDII, P98wet, and R01 (average annual no. wet days wrt 1mm), plus their relative biases (`relbias_p98wet_field`, `relbias_sdii_field`, `relbias_rx1day_field`).

```bash
ml-eval fast --x0 <ref.nc> --x1 <pred.nc> --var <variable> --output <prefix_or_dir> [--season <season>]
```

Writes `metrics_fast_field.zarr`, `metrics_fast_float.zarr`, `metrics_fast_psd.zarr`, `metrics_fast_tpsd.zarr`, and (for `pr`) `metrics_fast_pr_field.zarr`.

### 2. Climate-Change-Signal Workflow (`signal`)

Computes the change of each climatological index (mean/P01/P99 for non-precip variables; R01/SDII/RX1day for precip) between a historical and future period, for a single source (RCM-truth or a model). This workflow is source-agnostic and does not require ground truth - the signal *bias* between two sources (e.g. model vs. RCM-truth) is obtained downstream by comparing two `signal` output bundles.

```bash
ml-eval signal --hist <hist.nc> --fut <fut.nc> --var <variable> --output <prefix_or_dir> [--season <season>] [--member-num <int>]
```

Writes `metrics_signal_field.zarr`, `metrics_signal_series.zarr`, `metrics_signal_month.zarr` (always spanning all 12 months), and `metrics_signal_float.zarr`.

### 3. Slow-Track Workflow (`slow`)

Computes **distribution scores** (Wasserstein distance, FCSS, Perkins Skill Score, LHD, and histogram series), **Bias** for additional indices (interannual variability, P90, plus variable-specific indices for `pr`, `tasmax`, and `tasmin`), **temporal coherence**, and **correlation** metrics (Pearson and Spearman) for `x1` with respect to `x0`. This is the heavier counterpart to `fast`.

```bash
ml-eval slow --x0 <ref.nc> --x1 <pred.nc> --var <variable> --output <prefix_or_dir> [--season <season>]
```

Writes `metrics_slow_field.zarr`, `metrics_slow_series.zarr`, `metrics_slow_tcoh.zarr`, `metrics_slow_hist.zarr`, and variable-specific `metrics_slow_pr_field.zarr`, `metrics_slow_tasmax_field.zarr`, or `metrics_slow_tasmin_field.zarr`.

### 4. CORDEX-ML-Bench Workflow

Computes the [CORDEX-ML-Bench](https://github.com/WCRP-CORDEX/ml-benchmark) comparison metrics as scalar diagnostics and saves them together in one JSON file. Index biases are summarized as the spatial mean of their absolute values. For total precipitation (`pr`), the diagnostics are RMSE, climatological-mean bias, SDII bias, Rx1day bias, RALSD, and LHD. For maximum temperature (`tasmax`), the diagnostics are RMSE, climatological-mean bias, TXx bias, RALSD, PSS, and IAV bias. Precipitation is converted to mm/day before computing the metrics.

```bash
ml-eval benchmark --x0 <ref.nc> --x1 <pred.nc> --var pr|tasmax --output <prefix_or_dir_or_json> [--season <season>] [--max-members <int>]
```

`--output` may be an existing directory (writes `<dir>/metrics_benchmark.json`), a file prefix (writes `<prefix>_metrics_benchmark.json`) or a full path ending in `.json`. The file is a flat `{metric: value}` mapping (NaN written as `null`) plus an `attrs` entry describing the ensemble members used, e.g. (illustrative values for `pr`):

```json
{
  "bias_max1day": 3.01,
  "bias_mean": 0.09,
  "bias_sdii": 0.15,
  "lhd": 0.84,
  "ralsd": 0.008,
  "rmse": 3.12,
  "attrs": {"n_members": 10, "members": [0, 3, 5, 6, 7]}
}
```

`--x0` and `--x1` also accept a **quoted** glob pattern (e.g. `"test/*_century/target/pr_*.nc"`) to combine several files along time.

**Ensemble predictions.** If `x1` has a member dimension, members are handled as in the [CORDEX-ML-Bench paper](https://arxiv.org/abs/2606.29172). A random subset of up to `--max-members` members (default 5) is drawn with a fix seed, and shared by all metrics. From this subset, members are aggregated differently among metrics:

| Metric | Member aggregation |
|---|---|
| RMSE, climatological-mean bias | Metric over the ensemble mean |
| Rx1day/TXx bias, SDII bias | Index per member, bias averaged over members, then absolute value and spatial mean |
| LHD, PSS | Metric per member, averaged over members |
| RALSD, IAV bias | One random member of the subset |

The output JSON `attrs` record `n_members` (members in `x1`) and `members` (positions of the selected members; `null` without a member dimension). Use `--max-members 1` to evaluate a single random member.

### 5. Multi-Variate Workflow (`multivar`)

Computes **correlation** (Pearson and Spearman's rank) and **bivariate PDF scores** (PSS and LHD) between two variables for the reference and prediction datasets, along with their biases. When evaluating `tasmax` and `tasmin`, it also computes the annual maximum diurnal temperature range (`maxdtr`).

```bash
ml-eval multivar --x0 <ref.nc> --x1 <pred.nc> --var <variable> --var2 <second_variable> [--x0-var2 <ref_var2.nc>] [--x1-var2 <pred_var2.nc>] --output <prefix_or_dir> [--season <season>]
```

Writes `metrics_mv_field.zarr`, `metrics_mv_float.zarr`, and (when evaluating `tasmax` and `tasmin`) `metrics_dtr_field.zarr`.

### 6. Probabilistic Workflow (`prob`)

Computes **CRPS**, **Brier Score** (`bs50p`), and the **spread-error ratio** (`se_ssrat`) between `x0` and `x1`, evaluated across the full ensemble (no `--member-num` selection). Optionally sweeps sub-ensemble sizes with `--n-members` (e.g. `'2,4,6,8,10'`), stacking results along an `n_members` dimension.

```bash
ml-eval prob --x0 <ref.nc> --x1 <pred.nc> --var <variable> --output <prefix_or_dir> [--season <season>] [--n-members <sizes>]
```

Writes `metrics_prob_field.zarr` and `metrics_prob_float.zarr`.

### 7. Calendar-Day Quantiles (`cdquantiles`) and Extremes (`cdextremes`)

`cdquantiles` computes the 90th and 10th calendar-day percentiles (`quantile_var90p.nc` and `quantile_var10p.nc`) from a reference (or prediction) NetCDF file. Ensemble members are pooled into a single threshold by default (`--member-dim`, `--pool-members True`); `--pool-members False` writes one threshold per member instead, e.g. to study the ensemble spread separately.

```bash
ml-eval cdquantiles --x0 <ref.nc> --var <variable> --output <prefix_or_dir> [--member-dim <name>] [--pool-members <bool>]
```

`cdextremes` uses those calendar-day threshold files to compute biases in exceedance frequencies (`freq90p`, `freq10p`), warm/cold spell duration indices (`WSDI90p`, `CSDI10p`), and maximum spell lengths (`spell90p`, `spell10p`), writing `metrics_cdextremes.zarr`. Each threshold file should hold a single realisation, as the target does: the prediction threshold is applied to every prediction member. A per-member prediction threshold file is reduced to the member selected with `--member-num` if it has that member, else to its first member, with a warning.

```bash
ml-eval cdextremes --x0 <ref.nc> --x1 <pred.nc> --var <variable> --thresh-path-90p <q90.nc> --thresh-path-10p <q10.nc> [--thresh-path-pred-90p <pred_q90.nc>] [--thresh-path-pred-10p <pred_q10.nc>] --output <prefix_or_dir> [--season <season>]
```

#### Calendars, gaps and threshold files

Each percentile is taken over all years and a window of ±2 days around each day of year. The window follows the dates: missing days (gaps, or the months outside a season) add nothing to it, and it does not wrap from the end of the record to the start.

The length of the `dayofyear` dimension in the threshold files depends on the calendar of the input data:

| Data calendar | `dayofyear` | Notes |
|---|---|---|
| `standard`, `gregorian`, `proleptic_gregorian`, `julian` | 1–366 | Computed on a 365-day year with 29 February dropped, so every day has the same sample size, then laid out as a leap year: day 60 (29 February) takes the 28 February value, and 1 March is day 61 in every year. |
| `all_leap`, `366_day` | 1–366 | Used as they are. |
| `noleap`, `365_day` | 1–365 | Used as they are. |
| `360_day` | 1–360 | Used as they are. |

Days of the year that the input does not cover (e.g. when it holds one season only) are NaN in a 366-day threshold, and are left out of the others. `cdquantiles` warns about such days.

Threshold files carry no calendar, so `cdextremes` infers it from the length of `dayofyear`. It checks the target threshold against the calendar of `--x0` and the prediction threshold against the calendar of `--x1` (after `--x0` and `--x1` have been aligned), and converts a threshold that does not fit:

- to 366 days for calendars with 29 February, giving 29 February the 28 February value;
- to 365 days for `noleap` data from a 360-day threshold (a 366-day threshold is used as it is);
- to 360 days for `360_day` data, dropping 29 February first.

Conversions to or from 360 days map days by fraction of the year (as `convert_calendar(align_on="year")` does), so a value can move by up to about 3 days from its calendar date. A threshold that covers only part of the year cannot be checked, so it is used unchanged, with a warning.

`cdextremes` warns if the data needs days of year on which a threshold is NaN over the whole grid: no events are counted on those days, which biases the metrics low. It fails if the data needs days that are missing from a 365- or 360-day threshold. In both cases, restrict the evaluation to the days covered with `--season`.

Threshold files computed from data with 29 February by earlier versions of `cdquantiles` used a different day-of-year layout, which is read about one day out from March onwards. Recompute them.

In Python, `indices.threshold_dayofyear(time, threshold)` gives the `dayofyear` to look up for each time step, and `indices.match_threshold_calendar(threshold, calendar)` converts a threshold to suit a calendar. The indices that take a day-of-year threshold (`ann_freq_wrt_array`, `ann_spellfreq_wrt_array`, `ann_maxspell_wrt_array`, `ann_sum_wrt_array`) and the Brier score `diagnostics.bs_xr` use `threshold_dayofyear` themselves.

### 8. Binary-Event Workflow (`binaryevents`)

Computes daily **SAL** (Structure, Amplitude, Location) components and **Spatial Fractions Skill Score** (`sfss`) for precipitation (`--var pr`) comparing `x1` against `x0`, writing `metrics_binary_event_series.zarr`.

```bash
ml-eval binaryevents --x0 <ref.nc> --x1 <pred.nc> --var pr --output <prefix_or_dir> [--season <season>]
```

### Summary of CLI Outputs

| Subcommand | Output files | Format |
|---|---|---|
| `fast` | `metrics_fast_field.zarr`, `metrics_fast_float.zarr`, `metrics_fast_psd.zarr`, `metrics_fast_tpsd.zarr`, `metrics_fast_pr_field.zarr` (`pr` only) | Zarr |
| `signal` | `metrics_signal_field.zarr`, `metrics_signal_series.zarr`, `metrics_signal_month.zarr`, `metrics_signal_float.zarr` | Zarr |
| `slow` | `metrics_slow_field.zarr`, `metrics_slow_series.zarr`, `metrics_slow_tcoh.zarr`, `metrics_slow_hist.zarr`, `metrics_slow_{pr,tasmax,tasmin}_field.zarr` | Zarr |
| `benchmark` | `metrics_benchmark.json` | JSON |
| `multivar` | `metrics_mv_field.zarr`, `metrics_mv_float.zarr`, `metrics_dtr_field.zarr` (`tasmax`/`tasmin` only) | Zarr |
| `prob` | `metrics_prob_field.zarr`, `metrics_prob_float.zarr` | Zarr |
| `cdquantiles` | `quantile_var90p.nc`, `quantile_var10p.nc` | NetCDF |
| `cdextremes` | `metrics_cdextremes.zarr` | Zarr |
| `binaryevents` | `metrics_binary_event_series.zarr` (`pr` only) | Zarr |

### Output Cryptographic Integrity (`.sig` Files)

Every `.zarr` store and `.nc`/`.nc4` file written through `ml_evaluation.io.write_zarr` or `write_netcdf` automatically generates a sibling JSON signature file (`<output>.zarr.sig` or `<output>.nc.sig`) in the same directory using a zero-configuration, streaming `HMAC-SHA256` algorithm (`hmac-sha256-stream-v1`, 64 KiB chunks, constant O(1) memory):

```json
{
  "version": "1.0",
  "algorithm": "hmac-sha256-stream-v1",
  "target": "metrics_fast_field.zarr",
  "target_type": "zarr",
  "signature": "<hmac-sha256-hexdigest>"
}
```

- **Deterministic Zarr hashing:** Internal files of a `.zarr` store are traversed recursively in sorted relative POSIX path order (ignoring OS metadata files `.DS_Store`, `Thumbs.db`, and macOS AppleDouble `._*` files), feeding each relative path and file stream into `HMAC-SHA256` so signatures remain valid across `.zip`/`.tar.gz` compression and extraction.
- **Scoreboard ingestion & publishing policy:** When packaging evaluation outputs for upload to the Scoreboard backend, include the companion `.sig` files alongside every `.zarr` store and `.nc` file without altering or renaming the artifacts. Archives missing one or more `.sig` files can still be uploaded **only in `DRAFT` mode** and **cannot be published** (to publish, re-run `ml-evaluation` to regenerate the `.zarr`/`.nc` outputs together with their `.sig` files). Any tampered, corrupted, or mismatched `.sig` file is always rejected.
- **Local verification:** Use `ml_evaluation.signature.verify_artifact_signature(path)` to verify an artifact's integrity locally at any time.

### Docker Integration (Kubernetes ready)

You can run the CLI inside a Docker container without local dependencies. The container is configured with the Pixi environment installed and `pixi run` set as the entrypoint.

Build the image:

```bash
docker build -t ml-evaluation .
```

Run the container:

```bash
docker run --rm -v $(pwd):/data ml-evaluation ml-eval fast --x0 /data/ref.nc --x1 /data/pred.nc --var tasmax --output /data/eval_out
```

### Call the CLI directly as a module

```bash
pixi run -e dev python -m ml_evaluation.cli fast --x0 <ref.nc> --x1 <pred.nc> --var <variable> --output <prefix_or_dir> [--season <season>]
```

```bash
pixi run -e dev python -m ml_evaluation.cli slow --x0 <ref.nc> --x1 <pred.nc> --var <variable> --output <prefix_or_dir> [--season <season>]
```

### Optional Input Parameters for ml-eval

These optional flags are shared across most `ml-eval` subcommands (see `--help` on each command for exact availability):

```bash
--season <season>          # Filter by standard season (DJF, MAM, JJA, SON) or a single month (e.g. JAN)
--member-num <int>         # Evaluate a single ensemble member (>=0, selected by position) or the
                            #   ensemble mean (-1 or omitted). Ignored with a warning if no member
                            #   dimension is present. Not available on `prob`, `benchmark`, or `cdquantiles`.
--use-dask <bool>          # Use a Dask distributed client for parallel processing
                            #   (default: True; pass False to run without Dask)
```

Calendars are aligned automatically. A file labelled `standard` (or `gregorian`) that has no 29 February in its leap years is first treated as `noleap`. Then, when `--x0` and `--x1` use different calendars, both are converted to the one with the fewest days per year: `standard` and `noleap` become `noleap` (29 February is dropped); `standard` or `noleap` and `360_day` become `360_day`. Daily and sub-daily data are converted to `360_day` with `align_on="year"`: 5 or 6 days spread through each year are dropped and the rest are spread over the 360-day year, so no day is missing (dates move by up to about 3 days). Coarser data keeps its day and month. Only the time steps present in both datasets are evaluated.

______________________________________________________________________

## Visualisation Tools

Visualisation tools are provided in [`ml_evaluation/viz/`](ml_evaluation/viz/README.md) to turn the Zarr stores written by `ml-eval` into publication-ready figures so the evaluation step only needs to run once:

- **Scorecards (`plot_hexagon.py`, `plot_var_skill_scorecard.py`, `plot_multivar_signal_scorecard.py`, `plot_var_signal_scorecard.py`, `plot_multivar_probskill_scorecard.py`)**: Multivariate hexagon scorecards and per-variable heatmaps for skill, climate-change signal, and probabilistic ensemble metrics.
- **Spatial & Event Maps (`plot_diagnostic_maps.py`)**: Per-variable and multivariate maps of skill indices, climate-change signals, biases, and single-date events (`plot_var_skill_maps`, `plot_multivar_skill_maps`, `plot_var_signal_maps`, `plot_multivar_signal_maps`, `plot_var_event_maps`, `plot_multivar_event_maps`).
- **Time Series, PDFs & Domains (`plot_var_series.py`, `plot_var_pdf.py`, `plot_multivar_pdf.py`, `plot_domain.py`)**: Interannual signal/skill series, histogram overlays, and experiment domain outlines.

See [`ml_evaluation/viz/README.md`](ml_evaluation/viz/README.md) for the full API and [`notebooks/`](notebooks/) for a complete worked example.

______________________________________________________________________

## Development Tasks

The project contains a set of pre-configured development tasks defined in `pixi.toml` under the `dev` environment:

- **QA / Linting**: `pixi run -e dev qa`
- **Type Checking**: `pixi run -e dev type-check`
- **Unit Tests**: `pixi run -e dev unit-tests`
- **Update Templates**: `pixi run -e dev template-update`
- **Build Docs**: `pixi run -e dev docs-build`
- **Docker Build/Run**: `pixi run -e dev docker-build` and `pixi run -e dev docker-run`
- **Bump Version**: `pixi run -e dev bumpversion-[major|minor|patch]`

> **Versioning & Output Traceability:** `pyproject.toml` (`[project].version`) is the single source of truth for the package version (compatible with `pixi run bumpversion-{patch,minor,major}`) and is automatically recorded as the global `version` attribute in every generated Zarr and NetCDF output file.

To run all quality assurance tasks at once:

```bash
pixi run -e dev default
```

______________________________________________________________________

## How to Contribute Code

To collaborate on code development, you will need a GitHub account.

### Link Local Computer and GitHub

To Pull or Push between your local repository and GitHub, set up either:

- **SSH Key**: Follow the [GitHub SSH Guide](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/using-ssh-agent-forwarding).
- **Personal Access Token (PAT)**: Follow the [GitHub PAT Guide](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens).

### Clone the Repository

Clone the repository to your local machine:

```bash
git clone https://github.com/c3s-cordex-ml/ml-evaluation.git
cd ml-evaluation
```

Configure your local git user profile:

```bash
git config user.email "your.email@mail.com"
git config user.name "your github username"
```

### How to Add Indices and Performance Diagnostics

You can contribute via issues, pull requests, or direct commits:

#### 1. Raise an Issue on GitHub

- Click on the **Issues** tab.
- Click **New Issue** and describe your request.

#### 2. Submit a Pull Request (PR)

- Create a new feature branch:

  ```bash
  git branch branch_add_sal_score
  git checkout branch_add_sal_score
  ```

- Changes should be quality checked using Development Tasks above, e.g.

  **QA / Linting**: `pixi run -e dev qa`

- Stage, commit, and push your changes:

  ```bash
  git add .
  git commit -m "Add SAL score computation diagnostic"
  git push --set-upstream origin branch_add_sal_score
  ```

- Go to GitHub.com and click **Compare & pull request** to submit the PR.

### Licence Headers and Third-Party Code

- If you add or adapt code from another project, keep the original copyright and license notice with it:
  - Put an SPDX header (copyright holder and license) directly above the function, as for the existing third-party functions in ml_evaluation/evaluation/diagnostics.py.
  - Add the function to THIRD_PARTY_NOTICES.md, with the source location, modified or unmodified status, and also the full license text if this is a new source.
  - Add the license holder to NOTICE.

______________________________________________________________________

## License and Third-Party Code

ml-evaluation is released under the MIT License (see [LICENSE](LICENSE)).

Some functions are derived from third party MIT-licensed code. These functions are marked with SPDX headers in the source. Their source locations and full licence texts are given in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), with a summary in [NOTICE](NOTICE).

______________________________________________________________________

## Contributors

The people who have contributed to this project are listed in [CONTRIBUTORS](CONTRIBUTORS). The list is based on git history: git shortlog -s -e --no-merges.

______________________________________________________________________

## Acknowledgements

We acknowledge support from the Copernicus Climate Change Service (C3S), under contract C3S2_384, implemented by ECMWF on behalf of the European Union.

See also the credits page in the documentation (`docs/credits.md`).

______________________________________________________________________

## References

Kendon, E. J., Addison, H., Doury, A., Somot, S., Watson, P. A., Booth, B. B., ... & Scullion, C. (2025). Potential for machine learning emulators to augment regional climate simulations in provision of local climate change information. Bulletin of the American Meteorological Society, BAMS-D.
