# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""PennyLane interface for gate-based QDMI devices."""

# ruff: file-ignore[non-empty-init-module]

from __future__ import annotations

__lazy_modules__ = {
    "mqt.core.plugins.pennylane.device",
    "mqt.core.plugins.pennylane.exceptions",
    "mqt.core.plugins.pennylane.job",
}

import sys
from importlib.util import find_spec
from typing import TYPE_CHECKING

_HAS_CLASSIC = find_spec("pennylane") is not None
HAS_PENNYLANE = _HAS_CLASSIC or find_spec("pennylane2") is not None

__all__ = ["HAS_PENNYLANE"]

if TYPE_CHECKING or HAS_PENNYLANE:
    # Follow the SDK that loaded the plugin. Direct imports keep PennyLane Classic when available.
    # Remove this switch and the conditional imports when we drop PennyLane Classic (#3618).
    _USE_PENNYLANE2 = "pennylane2" in sys.modules or not _HAS_CLASSIC

    from mqt.core.plugins.pennylane.device import DDSIMDevice, QDMIDevice
    from mqt.core.plugins.pennylane.exceptions import (
        PennyLaneConfigurationError,
        PennyLaneExecutionError,
        PennyLaneTranslationError,
        PennyLaneValidationError,
        QDMIPluginError,
    )
    from mqt.core.plugins.pennylane.job import PennyLaneJob

    __all__ += [
        "DDSIMDevice",
        "PennyLaneConfigurationError",
        "PennyLaneExecutionError",
        "PennyLaneJob",
        "PennyLaneTranslationError",
        "PennyLaneValidationError",
        "QDMIDevice",
        "QDMIPluginError",
    ]
