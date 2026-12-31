# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Qiskit jobs for V2 primitives and QDMI backend execution."""

from __future__ import annotations

__lazy_modules__ = {
    "concurrent.futures",
    "copy",
    "datetime",
    "mqt.core.mlir._qiskit",
    "mqt.core.plugins.qiskit.exceptions",
    "mqt.core.qdmi",
    "numbers",
    "qiskit.result",
    "qiskit.result.models",
    "uuid",
}

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
from numbers import Integral
from os import getpid
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import uuid4

from qiskit.primitives import BasePrimitiveJob, PrimitiveResult, PubResult
from qiskit.providers import JobError, JobStatus, JobV1
from qiskit.result import Result
from qiskit.result.models import ExperimentResult, ExperimentResultData
from typing_extensions import override

from mqt.core.mlir._qiskit import ResultDecodingError, readout
from mqt.core.plugins.qdmi_batch import BatchJob, validate_limit
from mqt.core.plugins.qiskit.exceptions import CircuitValidationError, JobExecutionError, JobSubmissionError
from mqt.core.qdmi import Job as QDMIJobHandle

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence

    from mqt.core.mlir import CompiledProgram
    from mqt.core.plugins.qiskit.backend import QDMIBackend
    from mqt.core.typing import QDMIJobParameters

__all__ = ["QDMIJob"]


def __dir__() -> list[str]:
    return __all__


_Input = TypeVar("_Input")
_Pub = TypeVar("_Pub", bound=PubResult)


@lru_cache(maxsize=1)
def _workers(_pid: int) -> ThreadPoolExecutor:
    # A fork inherits the executor's queue but none of its worker threads.
    return ThreadPoolExecutor(thread_name_prefix="mqt-primitive")


class PrimitiveJob(BasePrimitiveJob[PrimitiveResult[_Pub], JobStatus]):
    """Run a V2 primitive asynchronously and retain its result or failure."""

    def __init__(self, evaluate: Callable[[], Iterable[_Pub]]) -> None:
        super().__init__(str(uuid4()))
        self._future = _workers(getpid()).submit(lambda: PrimitiveResult(evaluate(), metadata={"version": 2}))

    @override
    def result(self) -> PrimitiveResult[_Pub]:
        return self._future.result()

    @override
    def status(self) -> JobStatus:
        if not self.in_final_state():
            return JobStatus.RUNNING if self.running() else JobStatus.QUEUED
        if self.cancelled():
            return JobStatus.CANCELLED
        return JobStatus.ERROR if self._future.exception() is not None else JobStatus.DONE

    @override
    def done(self) -> bool:
        # Qiskit reserves done() for success. Future.done() includes cancellation and failure.
        return self.status() == JobStatus.DONE

    @override
    def running(self) -> bool:
        return self._future.running()

    @override
    def cancelled(self) -> bool:
        return self._future.cancelled()

    @override
    def in_final_state(self) -> bool:
        return self._future.done()

    @override
    def cancel(self) -> bool:
        return self._future.cancel()


def batch_job(
    groups: dict[int, dict[int, _Input]], execute: Callable[[Collection[_Input], int], Iterable[_Pub]]
) -> PrimitiveJob[_Pub]:
    """Run one batch per shot count.

    Returns:
        A job with results in the original PUB order.
    """

    def evaluate() -> Iterable[_Pub]:
        results: dict[int, _Pub] = {}
        for shots, group in groups.items():
            results.update(zip(group, execute(group.values(), shots), strict=True))
        return (results[i] for i in range(len(results)))

    return PrimitiveJob(evaluate)


def validate_seed(seed: int | None) -> int | None:
    """Return a Python integer suitable for a native job or capability query.

    Raises:
        ValueError: If the seed is outside the unsigned 32-bit range.
    """
    if seed is None:
        return None
    if not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        msg = "The base seed must be None or an unsigned 32-bit integer."
        raise ValueError(msg)
    return int(seed)


class QDMIJob(BatchJob["ExperimentResult"], JobV1):
    """Qiskit job wrapping one or more QDMI jobs.

    This class handles both single-circuit and multi-circuit execution,
    using native program lists where supported and independent jobs otherwise.
    Construction prepares an unsubmitted batch. The ordered ``programs`` tuple
    retains the compiled inputs, including the payload and readout layout.

    Args:
        backend: The backend this job runs on.
        programs: Compiled programs and their output-bit mappings.
        shots: Requested shots per circuit.
        memory: Whether to collect individual shots.
        max_retries: Lifetime replacement limit per confirmed failed entry;
            disabled by default. Cancelled or uncertain jobs are never retried.
        collection_threads: Number of jobs to collect at once. Use more than one only if
            the device supports concurrent calls on distinct jobs in one session.
        job_parameters: Custom submission parameters retained for replacements.
        reservation_id: Provider reservation retained for every submission and retry.
        seed: Base seed for the ordered programs in this job.
    """

    def __init__(
        self,
        backend: QDMIBackend,
        programs: Sequence[CompiledProgram],
        *,
        shots: int,
        memory: bool,
        max_retries: int = 0,
        collection_threads: int = 1,
        job_parameters: QDMIJobParameters | None = None,
        seed: int | None = None,
        reservation_id: str | None = None,
    ) -> None:
        """Prepare compiled programs without submitting or querying remote jobs.

        Raises:
            ValueError: If programs are empty or incompatible with the backend, or a limit is invalid.
            CircuitValidationError: If the shot count or classical output width is zero.
            JobError: If outputs cannot form Qiskit results or have inconsistent widths.
        """
        if not programs:
            msg = "QDMIJob requires at least one compiled program."
            raise ValueError(msg)
        JobV1.__init__(self, backend=backend, job_id="")
        self._backend: QDMIBackend = backend
        self.programs = tuple(programs)
        context = backend._job_context(job_parameters, reservation_id)  # ruff:ignore[private-member-access] Use the same parameters for probing and execution.
        self._shots = validate_limit("shots", shots, 1, CircuitValidationError)
        self._memory = memory
        self._result: Result | None = None
        self._headers: list[dict[str, Any]] = []
        self._result_layouts = []
        for index, program in enumerate(self.programs):
            width = program.result_width
            if width is None:
                msg = "Qiskit results require Boolean or classical-bit outputs."
                raise JobError(msg)
            if width == 0:
                msg = "The program needs at least one classical bit for measured output."
                raise CircuitValidationError(msg)
            header = getattr(program, "_qiskit_header", None)
            if header is None:
                header = {
                    "name": f"circuit-{index}",
                    "memory_slots": width,
                    "creg_sizes": [["c", width]],
                    "metadata": {},
                }
            layout = program.result_layout
            if layout is not None and len(layout.bits) != header["memory_slots"]:
                msg = "Serialized result layout does not match the circuit's classical width."
                raise JobError(msg)
            self._headers.append(header)
            self._result_layouts.append(layout)
        seed = validate_seed(seed)
        batch = context.batch(
            self.programs, self._shots, seed=seed, max_retries=validate_limit("max_retries", max_retries, 0)
        )
        super().__init__(batch, validate_limit("collection_threads", collection_threads, 1))

    @override
    def _error(self, message: str, *, submission: bool) -> JobSubmissionError | JobExecutionError:
        return (JobSubmissionError if submission else JobExecutionError)(message, job=self)

    @override
    def job_id(self) -> str:
        """Return the first accepted job ID, queried on demand.

        Raises:
            JobExecutionError: If no submission has been accepted.
        """
        if not self._job_id:
            if not self._batch.num_jobs:
                msg = "The batch has no accepted jobs."
                raise JobExecutionError(msg, job=self)
            self._job_id = self._batch.job(0).id
        return self._job_id

    @override
    def result(self) -> Result:
        """Get the result of the job.

        For multi-circuit jobs, this aggregates results from all submitted circuits.

        Returns:
            The result of the job with one ExperimentResult per circuit.

        Raises:
            JobExecutionError: If collection, automatic replacement or result assembly fails.
        """
        if self._result is not None:
            return self._result
        self._collect()
        try:
            self._result = Result(
                backend_name=self._backend.name,
                backend_version=self._backend.backend_version,
                job_id=self.job_id(),
                success=True,
                date=dt.datetime.now(dt.UTC).isoformat(),
                results=self._results.copy(),
            )
        except Exception as exc:
            msg = f"Failed to assemble Qiskit results: {exc}"
            raise JobExecutionError(msg, job=self) from exc
        return self._result

    @override
    def _readout(self, index: int, job: QDMIJobHandle, program_index: int) -> ExperimentResult:
        """Collect and validate one circuit's result.

        Returns:
            A Qiskit experiment with counts and, if requested, per-shot memory.

        Raises:
            JobError: If execution failed or the result cannot be decoded as the circuit's output.
        """
        header = self._headers[index]
        shots = self._shots
        try:
            data = readout(
                job,
                header["memory_slots"],
                shots,
                program_index,
                self._result_layouts[index],
                memory=self._memory,
            )
        except ResultDecodingError as exc:
            raise JobError(str(exc)) from exc
        except Exception as exc:
            if self._memory:
                exc.add_note("memory=True and QDMISampler require valid QDMI SHOTS results.")
            raise
        # Register sizes are pairs of a name and a width. Only user metadata
        # can contain arbitrary nested objects.
        header = {
            **header,
            "creg_sizes": [size.copy() for size in header["creg_sizes"]],
            "metadata": deepcopy(header["metadata"]),
        }
        return ExperimentResult(shots=shots, success=True, data=ExperimentResultData(**data), header=header)

    @override
    def status(self) -> JobStatus:
        """Refresh each pending job once.

        Returns:
            The aggregate Qiskit status across all programs.
        """
        with self._operation():
            status = self._batch.check()
        return {
            QDMIJobHandle.Status.DONE: JobStatus.DONE,
            QDMIJobHandle.Status.RUNNING: JobStatus.RUNNING,
            QDMIJobHandle.Status.CANCELED: JobStatus.CANCELLED,
            QDMIJobHandle.Status.SUBMITTED: JobStatus.QUEUED,
            QDMIJobHandle.Status.QUEUED: JobStatus.QUEUED,
            QDMIJobHandle.Status.CREATED: JobStatus.INITIALIZING,
            QDMIJobHandle.Status.FAILED: JobStatus.ERROR,
            None: JobStatus.ERROR,
        }[status]
