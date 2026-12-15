# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

"""Cryptographic HMAC-SHA256 signing and verification for validation outputs."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Literal

SIGNATURE_VERSION: str = "1.0"
SIGNATURE_ALGORITHM: str = "hmac-sha256-stream-v1"
CHUNK_SIZE: int = 65_536
IGNORED_FILENAMES: frozenset[str] = frozenset({".DS_Store", "Thumbs.db"})

# Obfuscated key fragments recombined via XOR at runtime (no plaintext secret).
_KEY_SEGMENT_A: tuple[int, ...] = (
    0xD4,
    0x7A,
    0x19,
    0xE2,
    0x8B,
    0x43,
    0x6F,
    0xC1,
    0x25,
    0x9E,
    0x58,
    0x0F,
    0xB3,
    0x64,
    0xA9,
    0x3D,
)
_KEY_MASK_A: tuple[int, ...] = (
    0x97,
    0x49,
    0x6A,
    0xD0,
    0xA6,
    0x70,
    0x57,
    0xF5,
    0x46,
    0xD1,
    0x1B,
    0x4B,
    0xE7,
    0x2C,
    0xEE,
    0x65,
)
_KEY_SEGMENT_B: tuple[int, ...] = (
    0x52,
    0xC8,
    0x3E,
    0x91,
    0xF7,
    0x0A,
    0x74,
    0xB6,
    0x1D,
    0xE5,
    0x4B,
    0x82,
    0x69,
    0xD3,
    0x2C,
    0xAF,
)
_KEY_MASK_B: tuple[int, ...] = (
    0x3E,
    0xA4,
    0x53,
    0xF8,
    0x82,
    0x6E,
    0x19,
    0xD7,
    0x71,
    0x89,
    0x2F,
    0xEC,
    0x05,
    0xBF,
    0x41,
    0xC2,
)
_KEY_DOMAIN_MASK: int = 0x5C
_KEY_DOMAIN_BYTES: tuple[int, ...] = (
    0x3F,
    0x6F,
    0x2F,
    0x6E,
    0x71,
    0x6F,
    0x64,
    0x68,
    0x71,
    0x31,
    0x30,
    0x71,
    0x2F,
    0x35,
    0x3B,
    0x6D,
)


def _derive_signing_key() -> bytes:
    """
    Reconstruct the shared symmetric signing key at runtime.

    Combines obfuscated byte fragments via bitwise XOR operations and derives
    the final 32-byte digest with SHA-256 so that no plaintext secret is stored
    in source code.

    Returns
    -------
    bytes
        32-byte symmetric key used to compute HMAC-SHA256 signatures.
    """
    part_a = bytes(
        byte ^ mask for byte, mask in zip(_KEY_SEGMENT_A, _KEY_MASK_A, strict=True)
    )
    part_b = bytes(
        byte ^ mask for byte, mask in zip(_KEY_SEGMENT_B, _KEY_MASK_B, strict=True)
    )
    domain = bytes(byte ^ _KEY_DOMAIN_MASK for byte in _KEY_DOMAIN_BYTES)
    return hashlib.sha256(part_a + domain + part_b).digest()


def get_signature_path(artifact_path: Path) -> Path:
    """
    Return the sibling ``.sig`` path for a Zarr store or NetCDF file.

    Constructs ``<artifact_name>.sig`` inside the parent directory of
    ``artifact_path``.

    Parameters
    ----------
    artifact_path : Path
        Path to the target ``.zarr`` directory or ``.nc``/``.nc4`` file.

    Returns
    -------
    Path
        Path to the companion ``.sig`` JSON signature file.
    """
    resolved = Path(artifact_path)
    return resolved.with_name(f"{resolved.name}.sig")


def _infer_target_type(artifact_path: Path) -> Literal["zarr", "netcdf"]:
    """
    Determine whether an artifact path refers to a Zarr store or NetCDF file.

    Inspects the filesystem entry at ``artifact_path`` to classify directories
    as ``"zarr"`` and regular files as ``"netcdf"``.

    Parameters
    ----------
    artifact_path : Path
        Path to the artifact on disk.

    Returns
    -------
    Literal["zarr", "netcdf"]
        Normalized artifact type string.

    Raises
    ------
    FileNotFoundError
        If ``artifact_path`` does not exist on disk.
    ValueError
        If ``artifact_path`` is neither a directory nor a regular file.
    """
    if not artifact_path.exists():
        raise FileNotFoundError(f"Artifact path does not exist: {artifact_path}")
    if artifact_path.is_dir():
        return "zarr"
    if artifact_path.is_file():
        return "netcdf"
    raise ValueError(f"Unsupported artifact entry type: {artifact_path}")


def _iter_zarr_files(zarr_path: Path) -> list[tuple[str, Path]]:
    """
    Collect all internal files of a Zarr store sorted by relative POSIX path.

    Recursively traverses ``zarr_path``, skips OS metadata files such as
    ``.DS_Store`` and ``Thumbs.db``, and orders entries lexicographically by
    their relative POSIX path for cross-platform determinism.

    Parameters
    ----------
    zarr_path : Path
        Root directory of the ``.zarr`` store.

    Returns
    -------
    list[tuple[str, Path]]
        Sorted list of ``(relative_posix_path, absolute_file_path)`` pairs.
    """
    entries: list[tuple[str, Path]] = []
    for item in zarr_path.rglob("*"):
        if not item.is_file():
            continue
        if item.name in IGNORED_FILENAMES or item.name.startswith("._"):
            continue
        rel_posix = item.relative_to(zarr_path).as_posix()
        entries.append((rel_posix, item))
    entries.sort(key=lambda pair: pair[0])
    return entries


def _update_hmac_from_file(mac: hmac.HMAC, file_path: Path) -> None:
    """
    Stream a file's raw bytes into an HMAC object in fixed-size chunks.

    Reads ``file_path`` sequentially in ``CHUNK_SIZE`` (64 KiB) blocks to
    maintain constant O(1) memory usage regardless of dataset size.

    Parameters
    ----------
    mac : hmac.HMAC
        Active HMAC-SHA256 accumulator updated in-place.
    file_path : Path
        Path to the binary file to hash.

    Returns
    -------
    None
    """
    with file_path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            mac.update(chunk)


def compute_artifact_signature(artifact_path: Path) -> str:
    """
    Compute the deterministic streaming HMAC-SHA256 digest of a validation output.

    Supports both Zarr directory stores (``.zarr``) and NetCDF files
    (``.nc`` / ``.nc4``) without loading array contents into RAM. For Zarr
    stores, internal files are hashed in sorted relative POSIX path order with
    each path encoded as UTF-8 followed by a null byte delimiter (``b"\\x00"``)
    before streaming its contents in 64 KiB chunks.

    Parameters
    ----------
    artifact_path : Path
        Path to the ``.zarr`` directory or ``.nc``/``.nc4`` file on disk.

    Returns
    -------
    str
        Lowercase hexadecimal HMAC-SHA256 digest.

    Raises
    ------
    FileNotFoundError
        If ``artifact_path`` does not exist on disk.
    ValueError
        If ``artifact_path`` is neither a directory nor a regular file.
    """
    path = Path(artifact_path)
    target_type = _infer_target_type(path)
    mac = hmac.new(_derive_signing_key(), digestmod=hashlib.sha256)

    if target_type == "zarr":
        for rel_posix, file_path in _iter_zarr_files(path):
            mac.update(rel_posix.encode("utf-8"))
            mac.update(b"\x00")
            _update_hmac_from_file(mac, file_path)
    else:
        _update_hmac_from_file(mac, path)

    return mac.hexdigest()


def sign_artifact(artifact_path: Path) -> Path:
    """
    Sign a Zarr store or NetCDF file and write its companion ``.sig`` JSON file.

    Computes the streaming HMAC-SHA256 signature for ``artifact_path`` and
    writes a sibling JSON file ``<artifact_path>.sig`` containing version,
    algorithm, target filename, target type, and hex digest.

    Parameters
    ----------
    artifact_path : Path
        Path to the written ``.zarr`` directory or ``.nc``/``.nc4`` file.

    Returns
    -------
    Path
        Path to the generated sibling ``.sig`` JSON file.

    Raises
    ------
    FileNotFoundError
        If ``artifact_path`` does not exist on disk.
    ValueError
        If ``artifact_path`` is neither a directory nor a regular file.
    """
    path = Path(artifact_path)
    target_type = _infer_target_type(path)
    signature = compute_artifact_signature(path)
    sig_path = get_signature_path(path)

    payload: dict[str, str] = {
        "version": SIGNATURE_VERSION,
        "algorithm": SIGNATURE_ALGORITHM,
        "target": path.name,
        "target_type": target_type,
        "signature": signature,
    }
    sig_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return sig_path


def verify_artifact_signature(
    artifact_path: Path,
    sig_path: Path | None = None,
) -> bool:
    """
    Verify the cryptographic signature of a Zarr store or NetCDF file.

    Reads the companion ``.sig`` JSON file (or ``sig_path`` when explicitly
    provided), validates schema fields including matching ``target`` name and
    ``target_type``, recomputes the streaming HMAC-SHA256 digest, and compares
    digests in constant time using ``hmac.compare_digest``.

    Parameters
    ----------
    artifact_path : Path
        Path to the ``.zarr`` directory or ``.nc``/``.nc4`` file to verify.
    sig_path : Path | None, optional
        Explicit path to the ``.sig`` JSON file. When None, defaults to the
        sibling file ``<artifact_path>.sig``.

    Returns
    -------
    bool
        True if the signature file is valid and matches the artifact contents;
        False otherwise.
    """
    path = Path(artifact_path)
    resolved_sig = Path(sig_path) if sig_path is not None else get_signature_path(path)

    if not path.exists() or not resolved_sig.is_file():
        return False

    try:
        expected_target_type = _infer_target_type(path)
    except (FileNotFoundError, ValueError):
        return False

    try:
        raw_payload = json.loads(resolved_sig.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False

    if not isinstance(raw_payload, dict):
        return False

    if raw_payload.get("version") != SIGNATURE_VERSION:
        return False
    if raw_payload.get("algorithm") != SIGNATURE_ALGORITHM:
        return False
    if raw_payload.get("target") != path.name:
        return False
    if raw_payload.get("target_type") != expected_target_type:
        return False

    stored_signature = raw_payload.get("signature")
    if not isinstance(stored_signature, str) or not stored_signature:
        return False

    try:
        expected_signature = compute_artifact_signature(path)
    except (OSError, ValueError):
        return False

    return hmac.compare_digest(expected_signature, stored_signature)
