# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Shared native QDMI execution support."""

from collections.abc import Mapping, Sequence
from typing import Annotated, overload

import numpy as np
from numpy.typing import NDArray

import mqt.core.mlir
import mqt.core.qdmi

class Readout:
    """Logical outcomes of a completed QDMI job, with bit zero on the left."""

    def __init__(
        self,
        job: mqt.core.qdmi.Job,
        result_width: int,
        shots: int,
        program_index: int = 0,
        result_layout: mqt.core.mlir.ResultLayout | None = None,
    ) -> None: ...
    @overload
    def counts(self) -> dict[str, int]:
        """Return counts for all output bits."""

    @overload
    def counts(self, bits: Sequence[int]) -> dict[str, int]:
        """Return counts in the requested bit order."""

    def probabilities(
        self, bits: Sequence[int]
    ) -> Annotated[NDArray[np.float64], {"shape": (None,), "order": "C", "device": "cpu"}]:
        """Return probabilities in the requested bit order."""

class Context:
    """Retain a QDMI device and target snapshot."""

    def __init__(
        self,
        device: mqt.core.qdmi.Device,
        *,
        program_format: mqt.core.qdmi.ProgramFormat | None = None,
        reservation_id: str | None = None,
        custom_parameters: Mapping[mqt.core.qdmi.CustomJobParameter, str | bool | int | float | bytes] | None = None,
    ) -> None:
        """Create an execution context from an open device with optional default job parameters."""

    def with_parameters(
        self,
        custom_parameters: Mapping[mqt.core.qdmi.CustomJobParameter, str | bool | int | float | bytes] | None,
        *,
        reservation_id: str | None = None,
    ) -> Context:
        """Reuse the device and target snapshot with new job parameters."""

    @property
    def environment(self) -> mqt.core.mlir.TargetEnvironment[mqt.core.mlir.CompiledProgram]:
        """Target environment used to compile programs for this context."""

    def suggest_batch_size(self, limit: int, shots: int, *, seed: int | None = None) -> int:
        """Probe a batch size up to limit for this format and shot count without submitting."""

    def batch(
        self,
        programs: tuple[mqt.core.mlir.CompiledProgram, ...],
        shots: int | Sequence[int],
        *,
        seed: int | None = None,
        max_retries: int = 0,
    ) -> mqt.core.qdmi.Batch:
        """Prepare an unsubmitted native batch and retain its payloads.

        Args:
            programs: Immutable tuple of compiled programs retained for retries.
            shots: A common shot count or one count per input.
            seed: Base seed, offset by the original input index on every submission.
            max_retries: Maximum automatic replacements per failed input.
        """
