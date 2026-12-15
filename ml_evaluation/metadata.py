# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import xarray as xr

import ml_evaluation


@dataclass(frozen=True)
class MetricMetadata:
    """
    CF-compliant metadata specification for a climate variable or evaluation metric.

    Holds standard CF attributes used to annotate xarray DataArrays and Datasets
    prior to serialization.

    Attributes
    ----------
    standard_name : str
        Canonical CF standard name or structured diagnostic descriptor.
    long_name : str
        Human-readable description of the variable or metric.
    units : str
        Physical units in canonical UDUNITS / CF format.
    cell_methods : str | None, optional
        Temporal or spatial aggregation method (e.g., ``"time: mean"``).
    """

    standard_name: str
    long_name: str
    units: str
    cell_methods: str | None = None

    def to_attrs(self) -> dict[str, str]:
        """
        Convert the metadata fields into a dictionary of CF attributes.

        Returns
        -------
        dict[str, str]
            Dictionary containing non-None CF attributes.
        """
        attrs: dict[str, str] = {
            "standard_name": self.standard_name,
            "long_name": self.long_name,
            "units": self.units,
        }
        if self.cell_methods is not None:
            attrs["cell_methods"] = self.cell_methods
        return attrs


VariableMetadata = MetricMetadata


VARIABLE_METADATA: dict[str, VariableMetadata] = {
    "tas": VariableMetadata(
        standard_name="air_temperature",
        long_name="Near-Surface Air Temperature",
        units="K",
        cell_methods="time: mean",
    ),
    "tasmax": VariableMetadata(
        standard_name="air_temperature",
        long_name="Daily Maximum Near-Surface Air Temperature",
        units="K",
        cell_methods="time: maximum",
    ),
    "tasmin": VariableMetadata(
        standard_name="air_temperature",
        long_name="Daily Minimum Near-Surface Air Temperature",
        units="K",
        cell_methods="time: minimum",
    ),
    "pr": VariableMetadata(
        standard_name="precipitation_flux",
        long_name="Precipitation",
        units="kg m-2 s-1",
        cell_methods="time: mean",
    ),
    "sfcWind": VariableMetadata(
        standard_name="wind_speed",
        long_name="Near-Surface Wind Speed",
        units="m s-1",
        cell_methods="time: mean",
    ),
    "uas": VariableMetadata(
        standard_name="eastward_wind",
        long_name="Eastward Near-Surface Wind",
        units="m s-1",
        cell_methods="time: mean",
    ),
    "vas": VariableMetadata(
        standard_name="northward_wind",
        long_name="Northward Near-Surface Wind",
        units="m s-1",
        cell_methods="time: mean",
    ),
    "hurs": VariableMetadata(
        standard_name="relative_humidity",
        long_name="Near-Surface Relative Humidity",
        units="%",
        cell_methods="time: mean",
    ),
    "rsds": VariableMetadata(
        standard_name="surface_downwelling_shortwave_flux_in_air",
        long_name="Surface Downwelling Shortwave Radiation",
        units="W m-2",
        cell_methods="time: mean",
    ),
    "rlds": VariableMetadata(
        standard_name="surface_downwelling_longwave_flux_in_air",
        long_name="Surface Downwelling Longwave Radiation",
        units="W m-2",
        cell_methods="time: mean",
    ),
    "psl": VariableMetadata(
        standard_name="air_pressure_at_mean_sea_level",
        long_name="Sea Level Pressure",
        units="Pa",
        cell_methods="time: mean",
    ),
    "dtr": VariableMetadata(
        standard_name="air_temperature_range",
        long_name="Diurnal Temperature Range",
        units="K",
        cell_methods="time: range",
    ),
    "tasmax_tasmin": VariableMetadata(
        standard_name="air_temperature_range",
        long_name="Diurnal Temperature Range",
        units="K",
        cell_methods="time: range",
    ),
}


COORDINATE_METADATA: dict[str, dict[str, str]] = {
    "lat": {
        "standard_name": "latitude",
        "long_name": "Latitude",
        "units": "degrees_north",
        "axis": "Y",
    },
    "latitude": {
        "standard_name": "latitude",
        "long_name": "Latitude",
        "units": "degrees_north",
        "axis": "Y",
    },
    "lon": {
        "standard_name": "longitude",
        "long_name": "Longitude",
        "units": "degrees_east",
        "axis": "X",
    },
    "longitude": {
        "standard_name": "longitude",
        "long_name": "Longitude",
        "units": "degrees_east",
        "axis": "X",
    },
    "time": {
        "standard_name": "time",
        "long_name": "Time",
        "axis": "T",
    },
    "y": {
        "standard_name": "projection_y_coordinate",
        "long_name": "Y Coordinate of Projection",
        "units": "m",
        "axis": "Y",
    },
    "x": {
        "standard_name": "projection_x_coordinate",
        "long_name": "X Coordinate of Projection",
        "units": "m",
        "axis": "X",
    },
    "rlat": {
        "standard_name": "grid_latitude",
        "long_name": "Latitude in Rotated Pole Grid",
        "units": "degrees",
        "axis": "Y",
    },
    "rlon": {
        "standard_name": "grid_longitude",
        "long_name": "Longitude in Rotated Pole Grid",
        "units": "degrees",
        "axis": "X",
    },
    "member": {
        "standard_name": "realization",
        "long_name": "Ensemble Member",
        "units": "1",
    },
    "diagnostic": {
        "long_name": "Evaluation Diagnostic Identifier",
    },
    "year": {
        "long_name": "Calendar Year",
        "units": "1",
    },
    "month": {
        "long_name": "Calendar Month",
        "units": "1",
    },
    "dayofyear": {
        "long_name": "Day of Year",
        "units": "1",
    },
    "n_members": {
        "long_name": "Number of Ensemble Members",
        "units": "1",
    },
    "wavenumber": {
        "long_name": "Spatial Wavenumber",
        "units": "1",
    },
    "freq": {
        "long_name": "Temporal Frequency",
        "units": "1",
    },
    "k": {
        "long_name": "Wavenumber",
        "units": "1",
    },
}


# Base metrics whose units follow the evaluated variable unless overridden.
_VAR_UNIT_METRICS: dict[str, MetricMetadata] = {
    "rmse": MetricMetadata(
        standard_name="root_mean_square_error",
        long_name="Root Mean Square Error",
        units="1",
        cell_methods="time: mean",
    ),
    "rmsefld": MetricMetadata(
        standard_name="root_mean_square_error",
        long_name="Root Mean Square Error",
        units="1",
        cell_methods="time: mean",
    ),
    "bias": MetricMetadata(
        standard_name="bias",
        long_name="Mean Bias",
        units="1",
        cell_methods="time: mean",
    ),
    "bias_mean": MetricMetadata(
        standard_name="bias",
        long_name="Mean Bias",
        units="1",
        cell_methods="time: mean",
    ),
    "mean_bias": MetricMetadata(
        standard_name="bias",
        long_name="Mean Bias",
        units="1",
        cell_methods="time: mean",
    ),
    "crps": MetricMetadata(
        standard_name="continuous_ranked_probability_score",
        long_name="Continuous Ranked Probability Score",
        units="1",
        cell_methods="time: mean",
    ),
    "crps_mean": MetricMetadata(
        standard_name="continuous_ranked_probability_score",
        long_name="Mean Continuous Ranked Probability Score",
        units="1",
        cell_methods="time: mean",
    ),
    "wd": MetricMetadata(
        standard_name="wasserstein_distance",
        long_name="Wasserstein Distance",
        units="1",
        cell_methods="time: mean",
    ),
    "wdh": MetricMetadata(
        standard_name="histogram_wasserstein_distance",
        long_name="Histogram-Based Wasserstein Distance",
        units="1",
        cell_methods="time: mean",
    ),
    "bins_hist": MetricMetadata(
        standard_name="histogram_bin_edges",
        long_name="Histogram Bin Edges",
        units="1",
        cell_methods="time: point",
    ),
}


# Dimensionless or fixed-unit metrics.
METRIC_METADATA: dict[str, MetricMetadata] = {
    "ralsd": MetricMetadata(
        standard_name="radially_averaged_log_spectral_distance",
        long_name="Radially Averaged Log-Spectral Distance",
        units="1",
        cell_methods="time: mean",
    ),
    "ralsdnorm": MetricMetadata(
        standard_name="normalized_radially_averaged_log_spectral_distance",
        long_name="Normalized Radially Averaged Log-Spectral Distance",
        units="1",
        cell_methods="time: mean",
    ),
    "tlsd": MetricMetadata(
        standard_name="temporal_log_spectral_distance",
        long_name="Temporal Log-Spectral Distance",
        units="1",
        cell_methods="area: mean",
    ),
    "tlsdnorm": MetricMetadata(
        standard_name="normalized_temporal_log_spectral_distance",
        long_name="Normalized Temporal Log-Spectral Distance",
        units="1",
        cell_methods="area: mean",
    ),
    "psd": MetricMetadata(
        standard_name="power_spectral_density",
        long_name="Spatial Power Spectral Density",
        units="1",
        cell_methods="time: mean",
    ),
    "psdnorm": MetricMetadata(
        standard_name="normalized_power_spectral_density",
        long_name="Normalized Spatial Power Spectral Density",
        units="1",
        cell_methods="time: mean",
    ),
    "tpsd": MetricMetadata(
        standard_name="temporal_power_spectral_density",
        long_name="Temporal Power Spectral Density",
        units="1",
        cell_methods="area: mean",
    ),
    "tpsdnorm": MetricMetadata(
        standard_name="normalized_temporal_power_spectral_density",
        long_name="Normalized Temporal Power Spectral Density",
        units="1",
        cell_methods="area: mean",
    ),
    "bs50p": MetricMetadata(
        standard_name="brier_score",
        long_name="Brier Score (50th Percentile Threshold)",
        units="1",
        cell_methods="time: mean",
    ),
    "se_ssrat": MetricMetadata(
        standard_name="spread_skill_ratio",
        long_name="Ensemble Spread-Skill Ratio",
        units="1",
        cell_methods="time: mean",
    ),
    "pcorr": MetricMetadata(
        standard_name="pearson_correlation_coefficient",
        long_name="Pearson Correlation Coefficient",
        units="1",
        cell_methods="time: mean",
    ),
    "scorr": MetricMetadata(
        standard_name="spearman_rank_correlation_coefficient",
        long_name="Spearman Rank Correlation Coefficient",
        units="1",
        cell_methods="time: mean",
    ),
    "mv_pcorr": MetricMetadata(
        standard_name="pearson_correlation_coefficient",
        long_name="Multivariate Pearson Correlation Coefficient",
        units="1",
        cell_methods="time: mean",
    ),
    "mv_scorr": MetricMetadata(
        standard_name="spearman_rank_correlation_coefficient",
        long_name="Multivariate Spearman Rank Correlation Coefficient",
        units="1",
        cell_methods="time: mean",
    ),
    "fcss": MetricMetadata(
        standard_name="fcss_distribution_skill_score",
        long_name="FCSS Distribution Skill Score",
        units="1",
        cell_methods="time: mean",
    ),
    "pss": MetricMetadata(
        standard_name="perkins_skill_score",
        long_name="Perkins Skill Score",
        units="1",
        cell_methods="time: mean",
    ),
    "lhd": MetricMetadata(
        standard_name="logarithmic_histogram_distance",
        long_name="Logarithmic Histogram Distance",
        units="1",
        cell_methods="time: mean",
    ),
    "tcoh": MetricMetadata(
        standard_name="temporal_coherence",
        long_name="Temporal Coherence",
        units="1",
        cell_methods="area: mean",
    ),
    "hist": MetricMetadata(
        standard_name="histogram_density",
        long_name="Histogram Probability Density",
        units="1",
        cell_methods="time: point",
    ),
    "sal_s": MetricMetadata(
        standard_name="sal_structure",
        long_name="SAL Structure Component",
        units="1",
        cell_methods="area: mean",
    ),
    "sal_a": MetricMetadata(
        standard_name="sal_amplitude",
        long_name="SAL Amplitude Component",
        units="1",
        cell_methods="area: mean",
    ),
    "sal_l": MetricMetadata(
        standard_name="sal_location",
        long_name="SAL Location Component",
        units="1",
        cell_methods="area: mean",
    ),
    "sal_l1": MetricMetadata(
        standard_name="sal_location_component_1",
        long_name="SAL Location First Sub-Component",
        units="1",
        cell_methods="area: mean",
    ),
    "sal_l2": MetricMetadata(
        standard_name="sal_location_component_2",
        long_name="SAL Location Second Sub-Component",
        units="1",
        cell_methods="area: mean",
    ),
    "sal_targ_num": MetricMetadata(
        standard_name="number_of_precipitation_objects",
        long_name="Number of Target Precipitation Objects",
        units="1",
        cell_methods="area: sum",
    ),
    "sal_pred_num": MetricMetadata(
        standard_name="number_of_precipitation_objects",
        long_name="Number of Predicted Precipitation Objects",
        units="1",
        cell_methods="area: sum",
    ),
    "sfss": MetricMetadata(
        standard_name="fractions_skill_score",
        long_name="Spatial Fractions Skill Score",
        units="1",
        cell_methods="area: mean",
    ),
}


# Climate indices: (standard_name, long_name, units_override_or_None, cell_methods).
# When units_override is None, the evaluated variable's canonical units are used.
_INDEX_SPECS: dict[str, tuple[str, str, str | None, str]] = {
    "mean": ("mean", "Mean", None, "time: mean"),
    "p01": ("1st_percentile", "1st Percentile", None, "time: quantile"),
    "p1": ("1st_percentile", "1st Percentile", None, "time: quantile"),
    "p90": ("90th_percentile", "90th Percentile", None, "time: quantile"),
    "p99": ("99th_percentile", "99th Percentile", None, "time: quantile"),
    "std": (
        "standard_deviation",
        "Daily Standard Deviation",
        None,
        "time: standard_deviation",
    ),
    "annstd": (
        "interannual_standard_deviation",
        "Interannual Standard Deviation",
        None,
        "time: standard_deviation",
    ),
    "acorr": ("lag1_autocorrelation", "Lag-1 Autocorrelation", "1", "time: mean"),
    "max1day": (
        "annual_maximum_1day",
        "Annual Maximum 1-Day Value",
        None,
        "time: maximum",
    ),
    "rx1day": (
        "annual_maximum_1day_precipitation",
        "Annual Maximum 1-Day Precipitation",
        None,
        "time: maximum",
    ),
    "min1day": (
        "annual_minimum_1day",
        "Annual Minimum 1-Day Value",
        None,
        "time: minimum",
    ),
    "max5day": (
        "annual_maximum_5day_precipitation",
        "Annual Maximum 5-Day Precipitation",
        None,
        "time: sum",
    ),
    "maxdtr": (
        "annual_maximum_diurnal_temperature_range",
        "Annual Maximum Diurnal Temperature Range",
        "K",
        "time: maximum",
    ),
    "sdii": (
        "simple_daily_intensity_index",
        "Annual Simple Daily Intensity Index",
        "mm day-1",
        "time: mean",
    ),
    "r1": ("wet_days_1mm", "Wet Days Frequency (>= 1 mm day-1)", "days", "time: sum"),
    "r01": ("wet_days_1mm", "Wet Days Frequency (>= 1 mm day-1)", "days", "time: sum"),
    "r10": (
        "heavy_precipitation_days_10mm",
        "Heavy Precipitation Days (>= 10 mm day-1)",
        "days",
        "time: sum",
    ),
    "r20": (
        "very_heavy_precipitation_days_20mm",
        "Very Heavy Precipitation Days (>= 20 mm day-1)",
        "days",
        "time: sum",
    ),
    "p90wet": (
        "wet_day_90th_percentile",
        "90th Percentile of Wet-Day Precipitation",
        None,
        "time: quantile",
    ),
    "p95wet": (
        "wet_day_95th_percentile",
        "95th Percentile of Wet-Day Precipitation",
        None,
        "time: quantile",
    ),
    "p98wet": (
        "wet_day_98th_percentile",
        "98th Percentile of Wet-Day Precipitation",
        None,
        "time: quantile",
    ),
    "p99wet": (
        "wet_day_99th_percentile",
        "99th Percentile of Wet-Day Precipitation",
        None,
        "time: quantile",
    ),
    "r95p": (
        "very_wet_days_precipitation_total",
        "Total Precipitation from Very Wet Days (> 95th Percentile)",
        None,
        "time: sum",
    ),
    "r99p": (
        "extremely_wet_days_precipitation_total",
        "Total Precipitation from Extremely Wet Days (> 99th Percentile)",
        None,
        "time: sum",
    ),
    "cdd": (
        "consecutive_dry_days",
        "Maximum Length of Dry Spell (Consecutive Dry Days)",
        "days",
        "time: maximum",
    ),
    "cwd": (
        "consecutive_wet_days",
        "Maximum Length of Wet Spell (Consecutive Wet Days)",
        "days",
        "time: maximum",
    ),
    "su": ("summer_days", "Summer Days (Daily Max Temp >= 25 C)", "days", "time: sum"),
    "hot": ("hot_days", "Hot Days (Daily Max Temp >= 35 C)", "days", "time: sum"),
    "ice": ("ice_days", "Ice Days (Daily Max Temp < 0 C)", "days", "time: sum"),
    "tropnight": (
        "tropical_nights",
        "Tropical Nights (Daily Min Temp >= 20 C)",
        "days",
        "time: sum",
    ),
    "frost": ("frost_days", "Frost Days (Daily Min Temp < 0 C)", "days", "time: sum"),
    "freq90p": (
        "exceedance_frequency_90th_percentile",
        "Frequency of Days Above 90th Calendar-Day Percentile",
        "1",
        "time: mean",
    ),
    "freq10p": (
        "exceedance_frequency_10th_percentile",
        "Frequency of Days Below 10th Calendar-Day Percentile",
        "1",
        "time: mean",
    ),
    "WSDI90p": (
        "warm_spell_duration_index",
        "Warm Spell Duration Index (> 90th Percentile)",
        "days",
        "time: sum",
    ),
    "CSDI10p": (
        "cold_spell_duration_index",
        "Cold Spell Duration Index (< 10th Percentile)",
        "days",
        "time: sum",
    ),
    "spell90p": (
        "maximum_warm_spell_duration",
        "Maximum Warm Spell Duration (> 90th Percentile)",
        "days",
        "time: maximum",
    ),
    "spell10p": (
        "maximum_cold_spell_duration",
        "Maximum Cold Spell Duration (< 10th Percentile)",
        "days",
        "time: maximum",
    ),
}


_PREFIX_LABELS: dict[str, tuple[str, str, bool]] = {
    "relbias_": ("relative_bias", "Relative Bias of", True),
    "reldelta_": (
        "relative_climate_change_signal",
        "Relative Climate Change Signal of",
        True,
    ),
    "bias_": ("bias", "Bias of", False),
    "delta_": ("climate_change_signal", "Climate Change Signal of", False),
    "targ_": ("target", "Reference (Target)", False),
    "pred_": ("prediction", "Predicted", False),
}


_SUFFIX_TOKENS: tuple[str, ...] = (
    "_series_min",
    "_series_max",
    "_series_std",
    "_field",
    "_float",
    "_series",
    "_month",
    "_x0",
    "_x1",
)


def _strip_suffix(name: str) -> tuple[str, str]:
    """
    Strip a known structural suffix from a diagnostic name.

    Parameters
    ----------
    name : str
        Raw metric or diagnostic identifier.

    Returns
    -------
    tuple[str, str]
        The base name and the stripped suffix (empty string if none matched).
    """
    for suffix in _SUFFIX_TOKENS:
        if name.endswith(suffix):
            return name[: -len(suffix)], suffix
    return name, ""


def _resolve_var_context(original_var: str | None) -> tuple[str, str]:
    """
    Resolve physical units and human-readable label for a base climate variable.

    Parameters
    ----------
    original_var : str | None
        Name of the climate variable being evaluated.

    Returns
    -------
    tuple[str, str]
        Tuple of ``(units, long_name)`` for the variable.
    """
    if original_var and original_var in VARIABLE_METADATA:
        meta = VARIABLE_METADATA[original_var]
        return meta.units, meta.long_name
    if original_var:
        return "1", original_var
    return "1", ""


def get_metric_metadata(
    name: str,
    original_var: str | None = None,
) -> MetricMetadata:
    """
    Resolve CF-compliant metadata for a variable, metric, or diagnostic name.

    Supports direct lookups in ``VARIABLE_METADATA``, ``METRIC_METADATA``, and
    ``_VAR_UNIT_METRICS``, as well as structured prefix/suffix combinations
    (e.g., ``bias_p99_field``, ``relbias_sdii_field``, ``delta_rx1day_float``).

    Parameters
    ----------
    name : str
        Variable or diagnostic identifier.
    original_var : str | None, optional
        Underlying climate variable name (e.g., ``"tasmax"``, ``"pr"``) used to
        contextualize physical units and descriptions.

    Returns
    -------
    MetricMetadata
        Resolved metadata specification.
    """
    if name in VARIABLE_METADATA:
        return VARIABLE_METADATA[name]

    var_units, var_label = _resolve_var_context(original_var)
    base, suffix = _strip_suffix(name)

    if base in _VAR_UNIT_METRICS:
        spec = _VAR_UNIT_METRICS[base]
        long_name = f"{spec.long_name} of {var_label}" if var_label else spec.long_name
        cell_methods = spec.cell_methods
        if suffix == "_float" and cell_methods == "time: mean":
            cell_methods = "time: mean area: mean"
        return MetricMetadata(
            standard_name=spec.standard_name,
            long_name=long_name,
            units=var_units,
            cell_methods=cell_methods,
        )

    if base in METRIC_METADATA:
        return METRIC_METADATA[base]

    if name in METRIC_METADATA:
        return METRIC_METADATA[name]

    for prefix, (std_prefix, label_prefix, is_relative) in _PREFIX_LABELS.items():
        if base.startswith(prefix):
            core = base[len(prefix) :]
            if core in _INDEX_SPECS:
                idx_std, idx_long, idx_units, idx_cell = _INDEX_SPECS[core]
                units = (
                    "1"
                    if is_relative
                    else (idx_units if idx_units is not None else var_units)
                )
                std_name = f"{std_prefix}_{idx_std}"
                long_name = f"{label_prefix} {idx_long}"
                if var_label:
                    long_name = f"{long_name} of {var_label}"
                return MetricMetadata(
                    standard_name=std_name,
                    long_name=long_name,
                    units=units,
                    cell_methods=idx_cell,
                )
            if core in METRIC_METADATA:
                m = METRIC_METADATA[core]
                units = "1" if is_relative else m.units
                long_name = f"{label_prefix} {m.long_name}"
                if var_label:
                    long_name = f"{long_name} of {var_label}"
                return MetricMetadata(
                    standard_name=f"{std_prefix}_{m.standard_name}",
                    long_name=long_name,
                    units=units,
                    cell_methods=m.cell_methods,
                )

    if base in _INDEX_SPECS:
        idx_std, idx_long, idx_units, idx_cell = _INDEX_SPECS[base]
        units = idx_units if idx_units is not None else var_units
        long_name = f"{idx_long} of {var_label}" if var_label else idx_long
        return MetricMetadata(
            standard_name=idx_std,
            long_name=long_name,
            units=units,
            cell_methods=idx_cell,
        )

    fallback_long = name.replace("_", " ").strip().title()
    return MetricMetadata(
        standard_name=name,
        long_name=fallback_long,
        units=var_units if original_var in VARIABLE_METADATA else "1",
        cell_methods=None,
    )


def build_global_attrs() -> dict[str, str]:
    """
    Build standard CF-1.8 global dataset attributes.

    Generates essential CF global metadata without ``title`` or ``history``
    attributes.

    Returns
    -------
    dict[str, str]
        Global attributes including ``Conventions``, ``source``, ``version``,
        and ``creation_date`` in ISO 8601 UTC format.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "Conventions": "CF-1.8",
        "source": "ml-evaluation",
        "version": ml_evaluation.__version__,
        "creation_date": timestamp,
    }


def _apply_consolidated_value_attrs(
    ds: xr.Dataset,
    original_var: str | None = None,
) -> None:
    """
    Populate CF attributes on a consolidated ``value`` variable.

    When a dataset has been consolidated along a ``diagnostic`` coordinate,
    resolves metadata for each diagnostic entry and assigns ``long_name``,
    ``units``, and optional ``standard_name`` / ``cell_methods`` to ``value``.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing a ``value`` data variable and ``diagnostic`` coordinate.
    original_var : str | None, optional
        Underlying climate variable name.

    Returns
    -------
    None
    """
    diag_names = [str(item) for item in ds["diagnostic"].values]
    if not diag_names:
        return

    metas = [
        get_metric_metadata(name, original_var=original_var) for name in diag_names
    ]
    attrs = dict(ds["value"].attrs)

    if len(metas) == 1:
        for key, val in metas[0].to_attrs().items():
            attrs.setdefault(key, val)
    else:
        default_long = (
            f"Evaluation diagnostics for {original_var}"
            if original_var
            else "Evaluation diagnostics"
        )
        attrs.setdefault("long_name", default_long)
        unique_units = {m.units for m in metas}
        if len(unique_units) == 1:
            attrs.setdefault("units", next(iter(unique_units)))
        else:
            attrs.setdefault("units", "mixed")
            attrs.setdefault(
                "diagnostic_units",
                ", ".join(f"{name}: {m.units}" for name, m in zip(diag_names, metas)),
            )

    ds["value"].attrs = attrs


def apply_cf_metadata(
    ds: xr.Dataset,
    original_var: str | None = None,
) -> xr.Dataset:
    """
    Inject CF-compliant metadata into an xarray Dataset.

    Populates missing variable attributes from the metadata catalog, preserves
    or completes standard spatiotemporal coordinate attributes, and adds
    CF-1.8 global dataset attributes without adding ``title`` or ``history``.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset to annotate.
    original_var : str | None, optional
        Underlying climate variable name (e.g., ``"tasmax"``, ``"pr"``) used to
        resolve units and descriptions for derived metrics.

    Returns
    -------
    xr.Dataset
        Shallow copy of the dataset with CF metadata applied.
    """
    annotated = ds.copy(deep=False)

    for var_name in annotated.data_vars:
        if var_name == "value" and "diagnostic" in annotated.coords:
            _apply_consolidated_value_attrs(annotated, original_var=original_var)
            continue

        meta = get_metric_metadata(str(var_name), original_var=original_var)
        var_attrs = dict(annotated[var_name].attrs)
        for key, val in meta.to_attrs().items():
            var_attrs.setdefault(key, val)
        annotated[var_name].attrs = var_attrs

    for coord_name in annotated.coords:
        coord_key = str(coord_name)
        if coord_key in COORDINATE_METADATA:
            coord_attrs = dict(annotated.coords[coord_name].attrs)
            for key, val in COORDINATE_METADATA[coord_key].items():
                coord_attrs.setdefault(key, val)
            annotated.coords[coord_name].attrs = coord_attrs

    global_attrs = dict(annotated.attrs)
    for key, val in build_global_attrs().items():
        global_attrs.setdefault(key, val)
    annotated.attrs = global_attrs

    return annotated
