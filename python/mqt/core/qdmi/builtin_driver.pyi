# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Configure the MQT Core QDMI driver."""

import os
from typing import Unpack

import mqt.core.qdmi
from mqt.core.typing import QDMISessionParameters

def add_manifest(manifest_path: str | bytes | os.PathLike[str | bytes]) -> None:
    """Register an installed device manifest before listing or opening devices."""

def registered_device_ids() -> list[str]:
    """List enabled stable IDs without loading devices or contacting providers.

    The first call fixes the MQT Core QDMI driver configuration.
    """

def open_device(device_id: str, **session_parameters: Unpack[QDMISessionParameters]) -> mqt.core.qdmi.Device:
    """Open an independent device session with the MQT Core QDMI driver.

    For accepted settings, see :class:`mqt.core.typing.QDMISessionParameters`.
    """
