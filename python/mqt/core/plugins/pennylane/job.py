# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""In-process recovery of a preprocessed PennyLane execution batch."""

from __future__ import annotations

__lazy_modules__ = {
    "itertools",
    "mqt.core.mlir._pennylane",
    "mqt.core.mlir._qdmi",
    "mqt.core.plugins.pennylane.exceptions",
    "numpy",
    "pennylane",
    "pennylane.measurements",
    "pennylane2",
    "pennylane2.measurements",
}

from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, cast

import numpy as np
from typing_extensions import override

from mqt.core.mlir._pennylane import samples
from mqt.core.mlir._qdmi import Readout
from mqt.core.plugins.pennylane import _USE_PENNYLANE2
from mqt.core.plugins.pennylane.exceptions import PennyLaneExecutionError
from mqt.core.plugins.qdmi_batch import BatchJob

if TYPE_CHECKING or _USE_PENNYLANE2:
    from pennylane2 import math
    from pennylane2.measurements import CountsMP, ExpectationMP, ProbabilityMP, VarianceMP
else:
    from pennylane import math
    from pennylane.measurements import CountsMP, ExpectationMP, ProbabilityMP, VarianceMP

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pennylane2.core.measurements import MeasurementProcess, SampleMeasurement
    from pennylane2.typing import Result, ResultBatch
    from pennylane2.wires import Wires

    from mqt.core.mlir import CompiledProgram
    from mqt.core.plugins.pennylane.device import QDMIDevice
    from mqt.core.qdmi import Job

__all__ = ["PennyLaneJob", "PreparedTape"]


@dataclass(slots=True)
class PreparedTape:
    """Keep the readout information needed after a tape has been consumed."""

    wires: Wires
    measurements: tuple[MeasurementProcess, ...]
    shots: tuple[int, ...]
    program: CompiledProgram | None = None


class PennyLaneJob(BatchJob[object]):
    """Retain results and attempts for one preprocessed device batch.

    Obtain this handle through ``device.last_job`` or an execution error's
    ``job`` attribute. Results have the device's preprocessed tape shape; they
    do not reconstruct an interrupted QNode or gradient calculation. Automatic
    retries use the device's setting at creation, applied over each entry's
    lifetime. Cancelled or uncertain jobs are never retried automatically.

    The indices for submission, attempts and collection refer to ``programs``,
    one per device execution after shot expansion. Only ``result()`` restores
    locally computed measurements and the original tape structure.
    """

    def __init__(
        self,
        device: QDMIDevice,
        tapes: Sequence[PreparedTape],
        *,
        single: bool,
    ) -> None:
        """Snapshot prepared programs and shot partitions before the first submission."""
        self._device = device
        context = device._context  # ruff:ignore[private-member-access] Use the device context that prepared the programs.
        self._tapes = tapes
        self._new_batch = bool(tapes)
        self._single = single
        self._copies: list[tuple[PreparedTape, int]] = []
        self._local: list[object] = []
        programs: list[CompiledProgram] = []
        for tape in tapes:
            if tape.program is None:
                self._local.extend(self._local_result(tape, shots) for shots in tape.shots)
                continue
            for shots in tape.shots:
                self._copies.append((tape, shots))
                programs.append(tape.program)
        self.programs = tuple(programs)
        batch = context.batch(
            self.programs,
            [shots for _, shots in self._copies],
            seed=context.reserve_seeds(len(self._copies)),
            max_retries=device._max_retries,  # ruff:ignore[private-member-access] Validated by the device.
        )
        super().__init__(batch, device._collection_threads)  # ruff:ignore[private-member-access] Validated by the device.

    @override
    def _error(self, message: str, *, submission: bool) -> PennyLaneExecutionError:
        return PennyLaneExecutionError(message, job=self)

    def _local_result(self, tape: PreparedTape, shots: int) -> object:
        wires = tape.wires
        measured = []
        samples = None
        for measurement in tape.measurements:
            if type(measurement) is CountsMP:
                selected = measurement.wires or wires
                measured.append(self._counts(measurement, selected, {"0" * len(selected): shots}))
            elif type(measurement) in {ProbabilityMP, ExpectationMP, VarianceMP}:
                # Repeating one outcome leaves its probabilities and moments unchanged.
                measured.append(
                    cast("SampleMeasurement", measurement).process_samples(
                        np.zeros((1, len(wires)), dtype=np.int8), wires
                    )
                )
            else:
                if samples is None:
                    samples = np.zeros((shots, len(wires)), dtype=np.int8)
                measured.append(cast("SampleMeasurement", measurement).process_samples(samples, wires))
        return measured[0] if len(measured) == 1 else tuple(measured)

    @staticmethod
    def _counts(measurement: CountsMP, wires: Wires, counts: dict[str, int]) -> object:
        if not measurement.all_outcomes and measurement.obs is None and measurement.eigvals() is None:
            return counts
        # PennyLane 2.0.0b1 loses the wire order without explicit wires (PennyLaneAI/pennylane#10677).
        processor = measurement if measurement.wires else CountsMP(wires=wires, all_outcomes=measurement.all_outcomes)
        return processor.process_counts(counts, wires)

    @staticmethod
    def _process_samples(tape: PreparedTape, values: np.ndarray) -> object:
        measured = tuple(
            cast("SampleMeasurement", measurement).process_samples(values, tape.wires)
            for measurement in tape.measurements
        )
        return measured[0] if len(measured) == 1 else measured

    @override
    def _readout(self, index: int, job: Job, program_index: int) -> object:
        tape, shots = self._copies[index]
        measurements = tape.measurements
        wires = tape.wires
        width = len(wires)
        layout = self.programs[index].result_layout
        if not all(
            type(m) in {CountsMP, ProbabilityMP} or (type(m) in {ExpectationMP, VarianceMP} and bool(m.wires))
            for m in measurements
        ):
            return self._process_samples(tape, samples(job, width, shots, program_index, layout))
        readout = Readout(job, width, shots, program_index, layout)
        measured = []
        for measurement in measurements:
            selection = measurement.wires or wires
            if type(measurement) is CountsMP:
                counts = readout.counts() if selection == wires else readout.counts(wires.indices(selection))
                measured.append(self._counts(measurement, selection, counts))
                continue
            value = readout.probabilities(wires.indices(selection))
            if type(measurement) is ProbabilityMP:
                measured.append(value)
            else:
                eigvals = measurement.eigvals()
                if type(measurement) is VarianceMP:
                    eigvals = math.asarray(eigvals, dtype="float64")
                mean = math.dot(value, eigvals)
                measured.append(mean if type(measurement) is ExpectationMP else math.dot(value, eigvals**2) - mean**2)
        return measured[0] if len(measured) == 1 else tuple(measured)

    @override
    def _record_submissions(self, first: int) -> None:
        end = self._batch.num_jobs
        self._device._submitted_jobs += end - first  # ruff:ignore[private-member-access] Update the device's read-only total.
        tracker = self._device.tracker
        new_batch, self._new_batch = self._new_batch, False
        if not tracker.active:
            return

        def record(**values: int) -> None:
            try:
                tracker.update(**values)
                tracker.record()
            except Exception as exc:
                raise PennyLaneExecutionError(str(exc), job=self) from exc

        if new_batch:
            record(batches=1, batch_len=len(self._tapes))
        for job in range(first, end):
            indices = self._batch.inputs(job)
            record(executions=len(indices), shots=self._copies[indices[0]][1] * len(indices))

    def result(self) -> Result | ResultBatch:
        """Collect, retry confirmed failures, and assemble the device's usual output.

        Submission or collection failures propagate
        :class:`~mqt.core.plugins.pennylane.exceptions.PennyLaneExecutionError`
        with this batch handle.

        Returns:
            Measurement results for the preprocessed input tapes.
        """
        self._collect()
        device = iter(self._results)
        local = iter(self._local)
        results = []
        for tape in self._tapes:
            copies = local if tape.program is None else device
            count = len(tape.shots)
            results.append(next(copies) if count == 1 else tuple(islice(copies, count)))
        if self._single:
            return cast("Result", results[0])
        return tuple(results)
