# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import tomllib


def _resolve_version() -> str:
    """
    Resolve the package version from ``pyproject.toml`` or installed metadata.

    Checks for ``pyproject.toml`` at the repository root first so editable
    local development reflects version bumps immediately without reinstalling.
    Falls back to installed package metadata and finally ``"0.0.0"`` if
    unavailable.

    Returns
    -------
    str
        Resolved semantic version string for ``ml-evaluation``.
    """
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject_path.is_file():
        with pyproject_path.open("rb") as f:
            data = tomllib.load(f)
        return str(data["project"]["version"])

    try:
        return version("ml-evaluation")
    except PackageNotFoundError:
        return "0.0.0"


__version__: str = _resolve_version()
