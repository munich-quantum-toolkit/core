# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Runtime support for the PennyLane QDMI device."""

from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Annotated

import numpy as np
import pennylane.tape
import pennylane2.core.qscript
from numpy.typing import NDArray

import mqt.core.mlir
import mqt.core.qdmi
from mqt.core.mlir._qdmi import Context as _ExecutionContext

class Context(_ExecutionContext):
    """Retain a QDMI device, target snapshot, and job parameters."""

    def __init__(
        self,
        device: mqt.core.qdmi.Device,
        *,
        reservation_id: str | None = None,
        custom_parameters: Mapping[mqt.core.qdmi.CustomJobParameter, str | bool | int | float | bytes] | None = None,
        program_format: mqt.core.qdmi.ProgramFormat | None = None,
        options: mqt.core.mlir.CompilationOptions | None = None,
        seed: int | None = None,
    ) -> None:
        """Create a context for native compilation and submission.

        Args:
            device: Open QDMI device retained for the context lifetime.
            custom_parameters: Provider-specific parameters keyed by slot.
            program_format: Preferred program format, or automatic selection.
            options: Compiler controls for each recorded program, or the defaults.
            seed: Optional base seed for the device stream.
            reservation_id: Provider reservation to use for all submitted jobs.

        Byte parameters are copied so later submissions do not borrow Python storage.
        """

    @property
    def options(self) -> mqt.core.mlir.CompilationOptions:
        """Compiler options of this device."""

    def compile(
        self, tape: pennylane.tape.QuantumScript | pennylane2.core.qscript.QuantumScript, wires: Sequence[Hashable]
    ) -> mqt.core.mlir.CompiledProgram | None:
        """Compile a preprocessed tape for this context's target.

        Args:
            tape: Tape with supported gates and measurement conditions.
            wires: Program wires in output order; touched wires are measured.

        Returns:
            The compiled program, or None if no operation touches a wire.
        """

    def tape_batch(
        self, copies: Iterable[tuple[mqt.core.mlir.CompiledProgram | None, int]], *, max_retries: int = 0
    ) -> mqt.core.qdmi.Batch:
        """Prepare one batch in tape and shot-vector order.

        Args:
            copies: Program and shot count for each copy. Use None when the
                measurement is known locally. Such copies retain their result
                positions and seed offsets without occupying a device job.
            max_retries: Maximum automatic replacements per failed copy.
        """

    @property
    def id(self) -> int:
        """Identifier used by Catalyst to retrieve this retained context."""

def samples(
    job: mqt.core.qdmi.Job,
    num_wires: int,
    shots: int,
    program_index: int = 0,
    result_layout: mqt.core.mlir.ResultLayout | None = None,
) -> Annotated[NDArray[np.int8], {"shape": (None, None), "order": "C", "device": "cpu"}]:
    """Return a shot-by-wire NumPy array in program wire order.

    Args:
        job: Completed provider job whose results are read.
        num_wires: Number of logical output columns after layout projection.
        shots: Positive expected number of rows.
        program_index: Program within a multi-program job.
        result_layout: Projection from provider output to program wires.

    Returns:
        A contiguous int8 array that owns its storage independently of the job.
        Ordered SHOTS are preferred; unavailable or empty shots fall back to
        histogram expansion, which preserves frequencies but has no shot order.
        Malformed results fail validation without fallback.
    """
