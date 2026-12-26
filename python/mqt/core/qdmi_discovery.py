# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Inspect QDMI manifests before configuring the driver."""

from __future__ import annotations

__lazy_modules__ = {"mqt.core._qdmi_discovery", "warnings"}

import warnings
from typing import TYPE_CHECKING

from mqt.core._qdmi_discovery import manifest_entries

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["installed_manifests"]


def installed_manifests() -> list[tuple[str, Path]]:
    """List QDMI manifests advertised by installed Python packages.

    Reads package metadata without importing providers, parsing manifests, or
    initializing the driver. Invalid metadata triggers a warning.

    Returns:
        Distribution names and absolute manifest paths in discovery order.
    """
    manifests: list[tuple[str, Path]] = []
    for entry, paths in manifest_entries():
        try:
            name = entry.dist.name if entry.dist is not None else None
        except Exception:  # ruff: ignore[catch-exception-or-base-exception] A broken metadata backend can also fail on lookup.
            name = None
        if not bool(name):
            warnings.warn(
                f"Skipping QDMI manifest entry point {entry.name!r}: missing distribution name",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        manifests.extend((name, path) for path in paths)
    return manifests
