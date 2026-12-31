# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Retained attempts and recovery of QDMI submissions."""

from __future__ import annotations

__lazy_modules__ = {"concurrent.futures", "itertools", "numbers", "threading"}

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from itertools import islice
from numbers import Integral
from threading import Lock
from typing import TYPE_CHECKING, Generic, NamedTuple, Protocol, Self, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
    from typing import Any

    from mqt.core.qdmi import Batch, Job, JobAttempt

__all__ = ["BatchJob", "Submission"]

_Result = TypeVar("_Result")


def validate_limit(name: str, value: object, minimum: int, error: type[Exception] = ValueError) -> int:
    """Return an integer limit or raise the adapter's validation error."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        msg = f"{name} must be an integer of at least {minimum}, got {value!r}."
        raise error(msg)
    return int(value)


class Submission(NamedTuple):
    """An accepted QDMI job and its input indices in program order."""

    handle: Job
    inputs: list[int]


_Input = TypeVar("_Input")
_Prepared = TypeVar("_Prepared")
_Job = TypeVar("_Job", bound="BatchJob[Any]")


class _Device(Protocol[_Job]):
    last_job: _Job | None


class BatchJob(ABC, Generic[_Result]):
    """Decode native QDMI batch results and retain SDK exceptions.

    The native batch owns all jobs, including earlier attempts. The SDK keeps
    decoded results and their original Python exceptions. A value of None
    marks an outstanding result. Operations on one batch are synchronous.
    """

    _busy = False

    def __init__(self, batch: Batch, collection_threads: int) -> None:
        """Attach an unsubmitted native batch."""
        self._batch = batch
        self._collection_threads = collection_threads
        self._results: list[_Result | None] = [None] * len(batch)
        self._read_errors: dict[int, BaseException] = {}

    @abstractmethod
    def _readout(self, index: int, job: Job, program_index: int) -> _Result:
        """Decode one program of a completed job."""

    @abstractmethod
    def _error(self, message: str, *, submission: bool) -> Exception:
        """Attach this batch to the SDK's error for the requested operation."""

    def _record_submissions(self, first: int) -> None:
        """Notify an optional tracker about newly accepted jobs."""

    @contextmanager
    def _operation(self, *, submission: bool = False) -> Generator[None, None, None]:
        if self._busy:
            msg = "A batch operation is already in progress."
            raise RuntimeError(msg)
        self._busy = True
        first = self._batch.num_jobs
        try:
            yield
        except TypeError as exc:
            if not submission:
                raise
            msg = "Expected distinct valid batch entry indices."
            raise ValueError(msg) from exc
        except RuntimeError as exc:
            if not submission:
                raise
            raise self._error(str(exc), submission=True) from exc
        finally:
            try:
                if submission or self._batch.num_jobs > first:
                    self._record_submissions(first)
            finally:
                self._busy = False

    @property
    def submissions(self) -> tuple[Submission, ...]:
        """Accepted jobs in submission order, including replacements. No provider queries."""
        return tuple(Submission(self._batch.job(i), self._batch.inputs(i)) for i in range(self._batch.num_jobs))

    def attempts(self, index: int) -> list[JobAttempt]:
        """Return the input's native attempt history. Job indices refer to :attr:`submissions`."""
        return self._batch.attempts(index)

    @property
    def read_errors(self) -> dict[int, BaseException]:
        """SDK decoding errors by input index from the last collection."""
        return self._read_errors.copy()

    def submit(self, indices: Sequence[int] | None = None) -> None:
        """Submit untouched entries, or all remaining untouched entries by default."""
        with self._operation(submission=True):
            self._batch.submit(indices)

    def _decode(self, index: int, job: Job, program: int) -> bool:
        try:
            self._results[index] = self._readout(index, job, program)
        except BaseException as exc:
            self._read_errors[index] = exc
            if not isinstance(exc, Exception):
                raise
            return False
        return self._results[index] is not None

    def collect(self) -> tuple[_Result | None, ...]:
        """Collect existing attempts without replacements or aggregate failure.

        Returns:
            Decoded results in input order, with None for missing results.
            Inspect :meth:`attempts` for provider errors and :attr:`read_errors`
            for SDK decoding errors.
        """
        self._collect(complete=False)
        return tuple(self._results)

    def _collect(self, *, complete: bool = True) -> None:
        with self._operation():
            self._read_errors.clear()
            try:
                self._batch.collect(self._decode, self._collection_threads, complete=complete)
            except RuntimeError as exc:
                if complete:
                    cause = next(iter(self._read_errors.values()), exc)
                    msg = str(exc) if cause is exc else f"{exc} {cause}"
                    raise self._error(msg, submission=False) from cause

    def resubmit(self, indices: Sequence[int], *, allow_unknown: bool = False) -> Self:
        """Replace failed or cancelled entries, retaining earlier attempts.

        Invalid indices or possible duplicate work raise ValueError.
        Unknown outcomes require ``allow_unknown=True`` and may duplicate work.
        Use :meth:`submit` for entries that have never been submitted.

        Returns:
            This job with the new attempts recorded.

        """
        with self._operation(submission=True):
            self._batch.resubmit(indices, allow_unknown=allow_unknown)
        return self

    def cancel(self) -> bool:
        """Disable automatic replacements and attempt every explicit cancellation.

        Returns:
            Whether all known handles accepted cancellation and no admission is uncertain.
        """
        with self._operation():
            return self._batch.cancel()

    @contextmanager
    def _submitting(self, device: _Device[Self], pool: ThreadPoolExecutor) -> Generator[None, None, None]:
        """Run just the native call off-thread, publishing the job before SDK tracking."""
        # An interrupt can land after enqueue but before submit returns the future.
        gate = Lock()
        pending = None

        def submit() -> None:
            with gate:
                if pending is not None:
                    self._batch.submit()

        def publish() -> None:
            if pending is None:
                return
            try:
                pending.result()
            finally:
                # A second interrupt must not publish a batch still being changed.
                while not pending.done():
                    with suppress(KeyboardInterrupt):
                        pending.exception()
                device.last_job = self

        with self._operation(submission=True):
            try:
                with gate:
                    pending = pool.submit(submit)
                yield
            finally:
                publish()


def submit_batches(
    device: _Device[_Job],
    inputs: Iterable[_Input],
    batch_size: int,
    prepare: Callable[[Iterator[_Input]], list[_Prepared]],
    make_job: Callable[[list[_Prepared]], _Job],
) -> Generator[_Job, None, None]:
    """Overlap one native submission with preparation of the next batch.

    Yields:
        Submitted SDK jobs. No submission is in flight while suspended.
    """
    batch_size = validate_limit("batch_size", batch_size, 1)
    device.last_job = None
    source = iter(inputs)
    prepared = prepare(islice(source, batch_size))
    with ThreadPoolExecutor(max_workers=1) as pool:
        while prepared:
            job = make_job(prepared)
            failure = None
            with job._submitting(device, pool):  # ruff:ignore[private-member-access] The SDK adapters share this internal operation.
                try:
                    prepared = prepare(islice(source, batch_size)) if len(prepared) == batch_size else []
                except Exception as exc:  # ruff:ignore[catch-exception-or-base-exception] Deliver the accepted job first.
                    failure = exc
            yield job
            if failure is not None:
                raise failure
