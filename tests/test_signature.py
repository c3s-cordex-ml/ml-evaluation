# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

"""Tests for HMAC-SHA256 cryptographic signing and verification of outputs."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import xarray as xr

from ml_evaluation.io import write_netcdf, write_zarr
from ml_evaluation.signature import (
    SIGNATURE_ALGORITHM,
    SIGNATURE_VERSION,
    compute_artifact_signature,
    get_signature_path,
    sign_artifact,
    verify_artifact_signature,
)


def _sample_dataset() -> xr.Dataset:
    """
    Create a small multi-dimensional xarray Dataset for signature testing.

    Returns
    -------
    xr.Dataset
        Synthetic climate diagnostic dataset with ``value`` and coordinates.
    """
    return xr.Dataset(
        {
            "value": xr.DataArray(
                np.arange(12, dtype=np.float64).reshape(2, 2, 3),
                dims=("diagnostic", "lat", "lon"),
                coords={
                    "diagnostic": ["rmse_field", "bias_mean_field"],
                    "lat": [45.0, 46.0],
                    "lon": [7.0, 8.0, 9.0],
                },
            )
        }
    )


def _zip_and_unzip(src_dir: Path, zip_path: Path, extract_dir: Path) -> None:
    """
    Compress all files under ``src_dir`` into ``zip_path`` and extract them.

    Parameters
    ----------
    src_dir : Path
        Source directory containing artifacts and ``.sig`` files.
    zip_path : Path
        Destination ``.zip`` archive path.
    extract_dir : Path
        Directory where the archive will be extracted.

    Returns
    -------
    None
    """
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(src_dir).as_posix())
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)


def _flip_first_byte(file_path: Path) -> None:
    """
    Modify a single byte inside ``file_path`` in place.

    Parameters
    ----------
    file_path : Path
        Target binary or text file to tamper with.

    Returns
    -------
    None
    """
    raw = bytearray(file_path.read_bytes())
    assert len(raw) > 0
    raw[0] ^= 0x01
    file_path.write_bytes(bytes(raw))


def test_write_zarr_and_netcdf_generate_valid_sig_files(tmp_path: Path) -> None:
    """
    Verify ``write_zarr`` and ``write_netcdf`` automatically create valid ``.sig`` files.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.

    Returns
    -------
    None
    """
    ds = _sample_dataset()
    zarr_path = tmp_path / "metrics_fast_field.zarr"
    nc_path = tmp_path / "quantile_var90p.nc"

    write_zarr(ds, str(zarr_path), mode="w", var="tasmax")
    write_netcdf(ds, str(nc_path), var="tasmax")

    zarr_sig = get_signature_path(zarr_path)
    nc_sig = get_signature_path(nc_path)

    assert zarr_sig == tmp_path / "metrics_fast_field.zarr.sig"
    assert nc_sig == tmp_path / "quantile_var90p.nc.sig"
    assert zarr_sig.is_file()
    assert nc_sig.is_file()

    zarr_payload = json.loads(zarr_sig.read_text(encoding="utf-8"))
    assert zarr_payload["version"] == SIGNATURE_VERSION
    assert zarr_payload["algorithm"] == SIGNATURE_ALGORITHM
    assert zarr_payload["target"] == "metrics_fast_field.zarr"
    assert zarr_payload["target_type"] == "zarr"
    assert len(zarr_payload["signature"]) == 64

    nc_payload = json.loads(nc_sig.read_text(encoding="utf-8"))
    assert nc_payload["version"] == SIGNATURE_VERSION
    assert nc_payload["algorithm"] == SIGNATURE_ALGORITHM
    assert nc_payload["target"] == "quantile_var90p.nc"
    assert nc_payload["target_type"] == "netcdf"
    assert len(nc_payload["signature"]) == 64

    assert verify_artifact_signature(zarr_path) is True
    assert verify_artifact_signature(nc_path) is True


def test_signature_persists_across_zip_roundtrip(tmp_path: Path) -> None:
    """
    Verify signatures remain valid after compressing and extracting via ZIP.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.

    Returns
    -------
    None
    """
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    ds = _sample_dataset()

    zarr_path = src_dir / "metrics_fast_float.zarr"
    nc_path = src_dir / "quantile_var10p.nc"
    write_zarr(ds, str(zarr_path), mode="w", var="pr")
    write_netcdf(ds, str(nc_path), var="pr")

    extract_dir = tmp_path / "extracted"
    _zip_and_unzip(src_dir, tmp_path / "bundle.zip", extract_dir)

    assert verify_artifact_signature(extract_dir / "metrics_fast_float.zarr") is True
    assert verify_artifact_signature(extract_dir / "quantile_var10p.nc") is True


def test_detect_zarr_chunk_single_byte_tampering(tmp_path: Path) -> None:
    """
    Verify modifying a single byte of a Zarr data chunk invalidates the signature.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.

    Returns
    -------
    None
    """
    zarr_path = tmp_path / "metrics_fast_field.zarr"
    write_zarr(_sample_dataset(), str(zarr_path), mode="w", var="tas")
    assert verify_artifact_signature(zarr_path) is True

    chunk_files = [
        p
        for p in sorted((zarr_path / "value").rglob("*"))
        if p.is_file() and p.name not in {"zarr.json", ".zarray", ".zattrs"}
    ]
    assert chunk_files, "Expected at least one chunk file inside value/"
    _flip_first_byte(chunk_files[0])

    assert verify_artifact_signature(zarr_path) is False


def test_detect_zarr_metadata_tampering_v3_and_v2(tmp_path: Path) -> None:
    """
    Verify modifying Zarr metadata files (``zarr.json``, ``.zattrs``, ``.zarray``) fails.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.

    Returns
    -------
    None
    """
    # 1. Zarr v3 metadata (zarr.json) written by write_zarr
    zarr_v3 = tmp_path / "v3_store.zarr"
    write_zarr(_sample_dataset(), str(zarr_v3), mode="w", var="tas")
    assert verify_artifact_signature(zarr_v3) is True

    v3_meta = zarr_v3 / "zarr.json"
    v3_meta.write_text(v3_meta.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert verify_artifact_signature(zarr_v3) is False

    # 2. Zarr v2 metadata (.zattrs and .zarray)
    zarr_v2 = tmp_path / "v2_store.zarr"
    (zarr_v2 / "value").mkdir(parents=True)
    (zarr_v2 / ".zgroup").write_text('{"zarr_format": 2}', encoding="utf-8")
    (zarr_v2 / ".zattrs").write_text('{"version": "0.1.0"}', encoding="utf-8")
    (zarr_v2 / "value" / ".zarray").write_text(
        '{"chunks": [2], "dtype": "<f8", "shape": [2]}', encoding="utf-8"
    )
    (zarr_v2 / "value" / "0").write_bytes(b"\x00" * 16)
    sign_artifact(zarr_v2)
    assert verify_artifact_signature(zarr_v2) is True

    # Tamper .zattrs
    (zarr_v2 / ".zattrs").write_text('{"version": "9.9.9"}', encoding="utf-8")
    assert verify_artifact_signature(zarr_v2) is False

    # Re-sign and tamper .zarray
    sign_artifact(zarr_v2)
    assert verify_artifact_signature(zarr_v2) is True
    (zarr_v2 / "value" / ".zarray").write_text(
        '{"chunks": [4], "dtype": "<f8", "shape": [2]}', encoding="utf-8"
    )
    assert verify_artifact_signature(zarr_v2) is False


def test_detect_netcdf_single_byte_tampering(tmp_path: Path) -> None:
    """
    Verify modifying a single byte in a NetCDF file invalidates its signature.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.

    Returns
    -------
    None
    """
    nc_path = tmp_path / "quantile_var90p.nc"
    write_netcdf(_sample_dataset(), str(nc_path), var="pr")
    assert verify_artifact_signature(nc_path) is True

    raw = bytearray(nc_path.read_bytes())
    raw[-1] ^= 0xFF
    nc_path.write_bytes(bytes(raw))

    assert verify_artifact_signature(nc_path) is False


def test_detect_added_or_deleted_file_in_zarr(tmp_path: Path) -> None:
    """
    Verify adding or removing any file inside a Zarr store invalidates its signature.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.

    Returns
    -------
    None
    """
    zarr_path = tmp_path / "metrics_slow_hist.zarr"
    write_zarr(_sample_dataset(), str(zarr_path), mode="w", var="tasmax")
    assert verify_artifact_signature(zarr_path) is True

    # Adding an extra file must fail verification
    injected = zarr_path / "injected_extra.bin"
    injected.write_bytes(b"extra")
    assert verify_artifact_signature(zarr_path) is False

    # Removing the extra file restores validity
    injected.unlink()
    assert verify_artifact_signature(zarr_path) is True

    # Deleting a legitimate internal file must fail verification
    value_meta = zarr_path / "value" / "zarr.json"
    assert value_meta.is_file()
    value_meta.unlink()
    assert verify_artifact_signature(zarr_path) is False


def test_os_hidden_files_are_ignored_in_zarr_signature(tmp_path: Path) -> None:
    """
    Verify OS junk files (``.DS_Store``, ``Thumbs.db``) do not affect Zarr hashes.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.

    Returns
    -------
    None
    """
    zarr_path = tmp_path / "metrics_fast_float.zarr"
    write_zarr(_sample_dataset(), str(zarr_path), mode="w", var="tas")
    original_sig = compute_artifact_signature(zarr_path)

    (zarr_path / ".DS_Store").write_bytes(b"mac_metadata")
    (zarr_path / "._zarr.json").write_bytes(b"mac_appledouble")
    (zarr_path / "value" / "._0").write_bytes(b"mac_appledouble_chunk")
    (zarr_path / "value" / "Thumbs.db").write_bytes(b"win_thumbs")

    assert compute_artifact_signature(zarr_path) == original_sig
    assert verify_artifact_signature(zarr_path) is True


def test_renamed_artifact_and_invalid_sig_fail_verification(tmp_path: Path) -> None:
    """
    Verify renaming an artifact or corrupting its ``.sig`` JSON fails verification.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.

    Returns
    -------
    None
    """
    zarr_path = tmp_path / "original.zarr"
    write_zarr(_sample_dataset(), str(zarr_path), mode="w", var="tas")
    orig_sig = get_signature_path(zarr_path)

    # Rename both the store and its .sig file without regenerating
    renamed_zarr = tmp_path / "renamed.zarr"
    renamed_sig = tmp_path / "renamed.zarr.sig"
    zarr_path.rename(renamed_zarr)
    orig_sig.rename(renamed_sig)

    assert verify_artifact_signature(renamed_zarr) is False

    # Corrupt JSON in .sig file
    renamed_sig.write_text("{not valid json", encoding="utf-8")
    assert verify_artifact_signature(renamed_zarr) is False

    # Missing .sig file
    renamed_sig.unlink()
    assert verify_artifact_signature(renamed_zarr) is False
