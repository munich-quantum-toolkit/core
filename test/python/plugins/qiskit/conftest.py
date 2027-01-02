# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Keep Python device doubles at the native snapshot boundary."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest

from mqt.core.mlir import PayloadSpecification, TargetEnvironment
from mqt.core.plugins.qiskit import QDMIBackend
from mqt.core.plugins.qiskit import backend as backend_module
from mqt.core.qdmi import CustomSessionParameter, Device, ProgramFormat

if TYPE_CHECKING:
    from collections.abc import Sequence

    from test_mock_backend import MockQDMIDevice

    from mqt.core.mlir import CompiledProgram


@pytest.fixture
def ddsim_backend() -> QDMIBackend:
    """Open a DDSIM backend for circuits of up to six qubits.

    Returns:
        A QDMIBackend instance wrapping the DDSIM device.
    """
    return QDMIBackend.from_device_id(
        "mqt.ddsim.default", session_parameters={"custom_parameters": {CustomSessionParameter.CUSTOM1: "6"}}
    )


@pytest.fixture
def mock_device_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshot Python device doubles; genuine devices use the native adapter."""
    native_environment = TargetEnvironment.from_device

    def environment(
        device: Device | MockQDMIDevice, *, program_format: ProgramFormat | None = None
    ) -> TargetEnvironment:
        if isinstance(device, Device):
            return native_environment(device, program_format=program_format)
        formats = device.supported_program_formats()
        chosen = program_format or next(iter(formats), None)
        if chosen is None:
            msg = "Device reports no supported program formats"
            raise ValueError(msg)
        if chosen not in formats:
            msg = "Device does not support the requested program format"
            raise ValueError(msg)
        return TargetEnvironment(device.target, PayloadSpecification.from_program_format(chosen))

    monkeypatch.setattr(TargetEnvironment, "from_device", environment)

    def context(device: Device) -> SimpleNamespace:
        return SimpleNamespace(environment=TargetEnvironment.from_device(device))

    def capture(backend: QDMIBackend, programs: Sequence[CompiledProgram], **_options: object) -> Mock:
        device = cast("MockQDMIDevice", backend.device)
        device.programs.extend((p.payload, p.program_format) for p in programs)
        return Mock(spec=["submit"])

    monkeypatch.setattr(backend_module, "Context", context)
    monkeypatch.setattr(backend_module, "QDMIJob", capture)
