# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Run CUDA-Q kernels on QDMI devices."""

# Keep CUDA-Q and the optional compiler lazy, including on the native path.
# ruff: file-ignore[import-outside-top-level]

from __future__ import annotations

__lazy_modules__ = {"base64"}

from base64 import b64encode
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from cudaq._experimental import CustomTarget

    from mqt.core.qdmi import Device
    from mqt.core.typing import QDMIJobParameters, QDMISessionParameters

__all__ = ["set_target"]

_PROGRAM_FORMATS = {
    "auto",
    "iqm-json",
    "qasm2",
    "qasm3",
    "qir-adaptive-module",
    "qir-adaptive-string",
    "qir-base-module",
    "qir-base-string",
}
_JOB_OPTIONS = frozenset(f"job_custom{index}" for index in range(1, 6))


def _encode_option(value: bytes) -> str:
    return "base64_" + b64encode(value).decode("ascii")


@cache
def _manifest_option(discover: Callable[[Callable[[Path], None]], None]) -> str:
    paths: list[Path] = []
    discover(paths.append)
    return _encode_option(b"\0".join(map(bytes, paths)))


def _native_target_options(
    discover: Callable[[Callable[[Path], None]], None], /, **options: str | int
) -> dict[str, str | int]:
    # Both Python distributions use this encoder with their own copy of discovery.
    for name, value in options.items():
        if not name or ";" in name or "\0" in name:
            msg = f"Invalid CUDA-Q target option name {name!r}."
            raise ValueError(msg)
        if isinstance(value, str) and (not value or ";" in value or "\0" in value or value.startswith("base64_")):
            options[name] = _encode_option(value.encode())
    options["__qdmi_manifests"] = _manifest_option(discover)
    return options


def set_target(
    device: str | Device,
    *,
    session_parameters: QDMISessionParameters | None = None,
    job_parameters: QDMIJobParameters | None = None,
    program_format: str = "auto",
    **job_options: str,
) -> CustomTarget | None:
    """Select a QDMI device for CUDA-Q.

    Uses CUDA-Q's native QDMI target if available. Otherwise, installs a Python
    endpoint for synchronous terminal sampling via CUDA-Q's experimental custom
    target interface. The Python endpoint returns aggregate counts.

    Args:
        device: Stable QDMI device ID or, for the Python endpoint, an open device.
        session_parameters: Session overrides for the Python endpoint. The native
            target uses the settings in the device manifest.
        job_parameters: Provider job parameters keyed by ``CustomJobParameter``.
            The native target accepts only string values.
        program_format: Target program format. By default, select a supported format.
        **job_options: Provider-defined string parameters ``job_custom1`` through
            ``job_custom5``.

    Returns:
        The custom target when using the Python endpoint.

    Raises:
        ImportError: CUDA-Q or the compiler support for the Python endpoint is unavailable.
        TypeError: An option is unknown or a job parameter has an unsupported type.
        ValueError: Invalid device or format, conflicting options, or session
            settings that cannot be applied to the selected target.
    """
    if not device:
        msg = "A stable QDMI device identifier is required."
        raise ValueError(msg)
    if not isinstance(device, str) and bool(session_parameters):
        msg = "session_parameters cannot be used with an already-open QDMI device."
        raise ValueError(msg)
    if program_format not in _PROGRAM_FORMATS:
        msg = f"Unknown QDMI program format {program_format!r}. Expected one of {', '.join(sorted(_PROGRAM_FORMATS))}."
        raise ValueError(msg)
    for name in job_options:
        if name not in _JOB_OPTIONS:
            msg = f"Unknown QDMI target option {name!r}."
            raise TypeError(msg)

    if job_parameters is not None and job_options:
        msg = "Pass either job_parameters or job_custom options, not both."
        raise ValueError(msg)

    try:
        import cudaq
    except ImportError as exc:
        msg = "The QDMI target requires CUDA-Q. Install the 'mqt-core[cudaq]' extra."
        raise ImportError(msg) from exc

    if cudaq.has_target("qdmi"):
        if not isinstance(device, str):
            msg = "The native CUDA-Q target requires a device ID."
            raise ValueError(msg)
        if bool(session_parameters):
            msg = "The native CUDA-Q target requires session settings in the QDMI device manifest."
            raise ValueError(msg)

        from mqt.core._qdmi_discovery import discover_qdmi_manifests

        if job_parameters is not None:
            from mqt.core.qdmi import CustomJobParameter

            for slot, value in job_parameters.items():
                if not isinstance(slot, CustomJobParameter) or not isinstance(value, str):
                    msg = "The native CUDA-Q target requires CustomJobParameter keys and string values."
                    raise TypeError(msg)
                job_options[f"job_{slot.name.lower()}"] = value
        options = _native_target_options(
            discover_qdmi_manifests, device=device, program_format=program_format, **job_options
        )
        cudaq.set_target("qdmi", **options)
        return None

    from mqt.core.plugins._cudaq_endpoint import set_python_target

    if job_options:
        from mqt.core.qdmi import CustomJobParameter

        job_parameters = {CustomJobParameter[name.removeprefix("job_").upper()]: v for name, v in job_options.items()}
    return set_python_target(device, program_format, job_parameters, session_parameters)
