# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Retained attempts and recovery of QDMI submissions."""

from __future__ import annotations

__lazy_modules__ = {"concurrent.futures", "contextlib", "numbers", "operator"}

import operator
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, replace
from enum import StrEnum
from numbers import Integral
from typing import TYPE_CHECKING, Generic, Self, SupportsIndex, TypeVar

from mqt.core.qdmi import Job

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable, Iterator, Sequence

__all__ = ["Batch", "BatchEntry", "FailureStage", "JobAttempt", "JobFailure"]

_Result = TypeVar("_Result")
_TERMINAL = {Job.Status.DONE, Job.Status.FAILED, Job.Status.CANCELED}


def validate_max_retries(value: object, error: type[Exception] = ValueError) -> int:
    """Return a nonnegative retry limit or raise the adapter's validation error."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        msg = f"max_retries must be a nonnegative integer, got {value!r}."
        raise error(msg)
    return int(value)


class FailureStage(StrEnum):
    """The operation that raised a retained failure."""

    SUBMISSION = "submission"
    TRACKING = "tracking"
    WAIT = "wait"
    STATUS = "status"
    EXECUTION = "execution"
    RESULT = "result"
    ASSEMBLY = "assembly"
    CANCELLATION = "cancellation"


@dataclass(frozen=True, slots=True)
class JobFailure:
    """An original exception and the operation that raised it."""

    stage: FailureStage
    cause: BaseException


@dataclass(frozen=True, slots=True)
class JobAttempt(Generic[_Result]):
    """One program attempt. Its status can be unknown even after its shared job finishes."""

    handle: Job | None = None
    program_index: int = 0
    status: Job.Status | None = None
    result: _Result | None = None
    failures: tuple[JobFailure, ...] = ()
    program_count: int = 1
    job_status: Job.Status | None = None


@dataclass(frozen=True, slots=True)
class BatchEntry(Generic[_Result]):
    """An input's ordered attempts; indices refer to the adapter's input batch."""

    input_index: int
    shot_index: int = 0
    attempts: tuple[JobAttempt[_Result], ...] = ()
    automatic_retries: int = 0

    @property
    def result(self) -> _Result | None:
        """Cached result of the latest attempt, or None when unavailable."""
        return self.attempts[-1].result if self.attempts else None


def _with_attempts(
    entry: BatchEntry[_Result], attempts: tuple[JobAttempt[_Result], ...], *, automatic: bool = False
) -> BatchEntry[_Result]:
    retries = entry.automatic_retries + automatic
    if type(entry) is BatchEntry:
        return BatchEntry(entry.input_index, entry.shot_index, attempts, retries)
    return replace(entry, attempts=attempts, automatic_retries=retries)


class Batch(ABC, Generic[_Result]):
    """Shared recovery engine for the QDMI adapters.

    A batch retains submission attempts and completed results so that an adapter
    can recover after a failure without repeating successful work. The adapter
    prepares all inputs before constructing the batch and converts device results
    to its own result type. A decoded result must not be None, which marks an
    unavailable result.

    Submit and recover work through the adapter's job handle. Operations on one
    batch are synchronous, and concurrent calls on the same batch are unsupported.

    Entries with the same group key share one multi-program job when the device
    accepts it. For a declined group, the batch probes for an upper count limit
    and splits the group into near-equal contiguous parts. It halves groups
    when the limit is unknown and halves any part the device still declines.

    Subclasses provide the SDK-specific submission, decoding and error handling.
    The job owns the attempts directly, without retaining callbacks to itself.
    """

    def __init__(
        self,
        entries: Sequence[BatchEntry[_Result]],
        *,
        max_retries: int,
        group_by: Sequence[Hashable] | None = None,
        seed: int | None = None,
    ) -> None:
        """Capture prepared entries and a lifetime retry limit.

        Raises:
            ValueError: If the retry limit is invalid or the base seed is outside the unsigned 32-bit integer domain.
        """
        self._entries = list(entries)
        self._max_retries = validate_max_retries(max_retries)
        self._cancelled = False
        self._submitting = False
        self._pool: ThreadPoolExecutor | None = None
        self._group_by = tuple(group_by) if group_by is not None else None
        if seed is not None:
            if isinstance(seed, SupportsIndex):
                seed = operator.index(seed)
            if not isinstance(seed, int) or seed not in range(2**32):
                msg = "The base seed must be None or an unsigned 32-bit integer."
                raise ValueError(msg)
        self._base_seed = seed
        self._group_limits: dict[Hashable, int] = {}
        # Selective recovery can observe job completion before all programs are queried.
        # Attempts retain each handle, so its identity is stable for the batch lifetime.
        self._finished_jobs: dict[int, Job.Status] = {}
        # A failed lookup can be retried. A provider returning None does not support it.
        self._retry_program_status: set[int] = set()

    @abstractmethod
    def _submit_programs(self, indices: Sequence[int]) -> Job | None:
        """Submit one group, returning None only when declined before admission."""

    @abstractmethod
    def _supports_programs(self, indices: Sequence[int]) -> bool:
        """Check the device's program count limit before submission."""

    @abstractmethod
    def _readout(self, index: int, job: Job, program_index: int) -> _Result:
        """Decode one program of a completed job."""

    @abstractmethod
    def _submission_error(self, message: str) -> Exception: ...

    @abstractmethod
    def _execution_error(self, message: str) -> Exception: ...

    def _record_submission(self, indices: Sequence[int]) -> None:
        """Notify an optional SDK tracker after retaining the job."""

    @property
    def entries(self) -> tuple[BatchEntry[_Result], ...]:
        """Immutable snapshots without querying the provider."""
        return tuple(self._entries)

    def _seed_for(self, index: int) -> int | None:
        """Return the seed for a group starting at the original program index."""
        return None if self._base_seed is None else (self._base_seed + index) % 2**32

    def _set_attempt(self, index: int, attempt: JobAttempt[_Result], position: int = -1) -> None:
        entry = self._entries[index]
        attempts = list(entry.attempts)
        attempts[position] = attempt
        self._entries[index] = _with_attempts(entry, tuple(attempts))

    def _record_failure(self, index: int, stage: FailureStage, cause: BaseException, position: int = -1) -> None:
        """Retain a failure without discarding the handle or a decoded result."""
        attempt = self._entries[index].attempts[position]
        self._set_attempt(index, replace(attempt, failures=(*attempt.failures, JobFailure(stage, cause))), position)

    def _validate_indices(self, indices: Sequence[int]) -> tuple[int, ...]:
        selected = tuple(indices)
        if any(not 0 <= index < len(self._entries) for index in selected) or len(set(selected)) != len(selected):
            msg = "Indices must be distinct valid batch entry indices."
            raise ValueError(msg)
        return selected

    def submit(self, indices: Sequence[int] | None = None) -> None:
        """Submit untouched entries, or all remaining untouched entries by default.

        Raises:
            ValueError: If a selected entry has already been attempted.
        """
        selected = (
            tuple(i for i, entry in enumerate(self._entries) if not entry.attempts)
            if indices is None
            else self._validate_indices(indices)
        )
        if any(self._entries[index].attempts for index in selected):
            msg = "Selected entries have already been attempted; use resubmit() to replace them."
            raise ValueError(msg)
        self._submit_entries(selected)

    def _submit_entries(self, indices: Sequence[int], *, automatic: bool = False) -> None:
        """Submit selected entries, retaining earlier work if admission fails.

        The adapter's submission error preserves the original cause.

        Raises:
            RuntimeError: If a callback tries to submit more work on this batch.
        """
        if not indices:
            return
        # A tracker can call back into the batch while later groups are still untouched.
        if self._submitting:
            msg = "Batch submission is already in progress."
            raise RuntimeError(msg)
        self._submitting = True
        try:
            self._submit_groups(indices, automatic=automatic)
        finally:
            self._submitting = False

    def _submit_groups(self, indices: Sequence[int], *, automatic: bool) -> None:
        groups: dict[Hashable, list[int]] = {}
        for index in indices:
            key = self._group_by[index] if self._group_by is not None else index
            groups.setdefault(key, []).append(index)
        for key, group in groups.items():
            start = 0
            if self._base_seed is not None:
                # A single job seed can encode only consecutive original indices.
                for pos in range(1, len(group)):
                    if group[pos] != group[pos - 1] + 1:
                        self._submit_group(key, group[start:pos], automatic=automatic)
                        start = pos
            self._submit_group(key, group[start:] if start else group, automatic=automatic)

    def _submit_group(self, key: Hashable, group: Sequence[int], *, automatic: bool) -> None:
        limit = self._group_limits.get(key)
        if limit is None or len(group) <= limit:
            if self._admit(group, automatic=automatic):
                return
            limit = self._supported_count(group)
            if not 0 < limit < len(group):
                # The device declined the group for another reason or cannot check support.
                self._admit_parts(group, 2, automatic=automatic)
                return
            self._group_limits[key] = limit
        self._admit_parts(group, (len(group) + limit - 1) // limit, automatic=automatic)

    def _supported_count(self, group: Sequence[int]) -> int:
        """Return the largest accepted leading program count, or 0 without a support check.

        A failed check raises the adapter's submission error before any part is admitted.
        """
        # shortcut: bisection assumes one upper count limit; a lower count limit above half of
        # it (for example, a minimum total shot count) can hide that limit, and halving takes over.
        low, high = 0, len(group) + 1
        while high - low > 1:
            middle = (low + high) // 2
            try:
                supported = self._supports_programs(group[:middle])
            except Exception as exc:
                msg = f"Failed to check device support for batch entries {list(group)}: {exc}"
                raise self._submission_error(msg) from exc
            if supported:
                low = middle
            else:
                high = middle
        return low

    def _admit_parts(self, group: Sequence[int], parts: int, *, automatic: bool) -> None:
        """Admit near-equal contiguous parts in order, halving each declined part."""
        size, larger = divmod(len(group), parts)
        start = 0
        for part in range(parts):
            end = start + size + (part < larger)
            chunk = group[start:end]
            start = end
            if not self._admit(chunk, automatic=automatic):
                self._admit_parts(chunk, 2, automatic=automatic)

    def _admit(self, indices: Sequence[int], *, automatic: bool) -> bool:
        try:
            handle = self._submit_programs(indices)
        except BaseException as exc:
            self._retain(indices, None, automatic=automatic)
            raise self._submission_failure(indices, FailureStage.SUBMISSION, exc) from exc
        if handle is None:
            # A definite refusal consumes neither an attempt nor a retry.
            if len(indices) == 1:
                msg = f"The device declined the program before submission (entry {indices[0]})."
                raise self._submission_error(msg)
            return False

        self._retain(indices, handle, automatic=automatic)
        try:
            self._record_submission(indices)
        except BaseException as exc:
            raise self._submission_failure(indices, FailureStage.TRACKING, exc) from exc
        return True

    def _retain(self, indices: Sequence[int], handle: Job | None, *, automatic: bool) -> None:
        for program_index, index in enumerate(indices):
            entry = self._entries[index]
            attempt: JobAttempt[_Result] = JobAttempt(
                handle=handle, program_index=program_index, program_count=len(indices)
            )
            self._entries[index] = _with_attempts(entry, (*entry.attempts, attempt), automatic=automatic)

    def _submission_failure(self, indices: Sequence[int], stage: FailureStage, exc: BaseException) -> Exception:
        for index in indices:
            self._record_failure(index, stage, exc)
        if not isinstance(exc, Exception):
            raise exc
        msg = f"Failed to submit batch entries {list(indices)}: {exc}"
        return self._submission_error(msg)

    def _status_pending(self, index: int) -> bool:
        return index in self._retry_program_status or self._entries[index].attempts[-1].job_status not in _TERMINAL

    def _job_groups(self, indices: Sequence[int]) -> Collection[list[int]]:
        if self._pool is not None:
            # A second interruption can end collection while its workers still update attempts.
            self._pool.shutdown()
        groups: dict[int, list[int]] = {}
        for index in indices:
            attempts = self._entries[index].attempts
            if not attempts:
                continue
            attempt = attempts[-1]
            if attempt.handle is not None and attempt.result is None:
                groups.setdefault(id(attempt.handle), []).append(index)
        return groups.values()

    def _refresh_group(self, group: list[int], *, wait: bool = False) -> None:
        pending = [i for i in group if self._status_pending(i)]
        if not pending:
            return
        handle = self._entries[pending[0]].attempts[-1].handle
        assert handle is not None
        job_id = id(handle)
        aggregate = self._finished_jobs.get(job_id)
        if aggregate is None:
            stage = FailureStage.WAIT if wait else FailureStage.STATUS
            try:
                if wait and not handle.wait():
                    msg = "Timed out waiting for the QDMI job."
                    raise TimeoutError(msg)  # ruff:ignore[raise-within-try] Record timeouts with other wait failures.
                stage = FailureStage.STATUS
                aggregate = handle.check()
            except BaseException as exc:
                for index in pending:
                    attempt = self._entries[index].attempts[-1]
                    self._set_attempt(index, replace(attempt, status=None))
                    self._record_failure(index, stage, exc)
                if not isinstance(exc, Exception):
                    raise
                return
            if aggregate in _TERMINAL and self._entries[pending[0]].attempts[-1].program_count > 1:
                self._finished_jobs[job_id] = aggregate
        # Resolve individual outcomes before attributing an aggregate failure.
        for index in pending:
            attempt = self._entries[index].attempts[-1]
            try:
                status = aggregate
                if attempt.program_count > 1 and aggregate in {Job.Status.FAILED, Job.Status.CANCELED}:
                    status = handle.get_program_status(attempt.program_index)
            except BaseException as exc:
                self._retry_program_status.add(index)
                self._set_attempt(index, replace(attempt, status=None, job_status=aggregate))
                self._record_failure(index, FailureStage.STATUS, exc)
                if not isinstance(exc, Exception):
                    raise
            else:
                self._retry_program_status.discard(index)
                self._set_attempt(index, replace(attempt, status=status, job_status=aggregate))

    def _statuses(self) -> tuple[Job.Status | None, ...]:
        """Query each shared job once and return ordered per-entry outcomes.

        Provider query failures propagate after being retained on the attempts.

        Returns:
            None for untouched entries or unknown program outcomes.

        """
        for group in self._job_groups(range(len(self._entries))):
            self._refresh_group(group)
            for index in group:
                attempt = self._entries[index].attempts[-1]
                if attempt.status is None and self._status_pending(index) and attempt.failures:
                    raise attempt.failures[-1].cause
        return tuple(entry.attempts[-1].status if entry.attempts else None for entry in self._entries)

    @staticmethod
    def _validate_max_workers(max_workers: int) -> None:
        if isinstance(max_workers, bool) or not isinstance(max_workers, Integral) or max_workers < 1:
            msg = "max_workers must be a positive integer."
            raise ValueError(msg)

    def collect(self, *, max_workers: int = 1) -> tuple[BatchEntry[_Result], ...]:
        """Collect existing attempts without replacements or aggregate failure.

        Args:
            max_workers: Limit concurrent jobs. Use more than one only if the
                device supports concurrent calls on distinct jobs in one session.

        Returns:
            Ordered entry snapshots, including every recorded failure.
        """
        self._validate_max_workers(max_workers)
        self._collect(range(len(self._entries)), max_workers)
        return self.entries

    def _collect(self, indices: Sequence[int], max_workers: int) -> None:
        groups = self._job_groups(indices)
        if max_workers == 1 or len(groups) < 2:
            for group in groups:
                self._collect_group(group)
            return
        # Keep all calls on a shared handle on the same worker.
        with ThreadPoolExecutor(max_workers=max_workers) as self._pool:
            for _ in self._pool.map(self._collect_group, groups):
                pass

    def _collect_group(self, group: list[int]) -> None:
        self._refresh_group(group, wait=True)
        for index in group:
            attempt = self._entries[index].attempts[-1]
            if self._terminal_failure(attempt) or attempt.status is None:
                continue
            if attempt.status != Job.Status.DONE:
                msg = f"QDMI program did not complete successfully: {attempt.status.name}."
                self._record_failure(index, FailureStage.EXECUTION, RuntimeError(msg))
                continue
            assert attempt.handle is not None
            try:
                result = self._readout(index, attempt.handle, attempt.program_index)
                self._set_attempt(index, replace(attempt, result=result))
            except BaseException as exc:
                self._record_failure(index, FailureStage.RESULT, exc)
                if not isinstance(exc, Exception):
                    raise

    @staticmethod
    def _terminal_failure(attempt: JobAttempt[_Result]) -> bool:
        return (
            attempt.status in {Job.Status.FAILED, Job.Status.CANCELED}
            and bool(attempt.failures)
            and attempt.failures[-1].stage is FailureStage.EXECUTION
        )

    def _complete(self, max_workers: int) -> None:
        """Collect and replace confirmed failures within each entry's lifetime budget."""
        self._collect(range(len(self._entries)), max_workers)
        while not self._cancelled:
            retry = [
                index
                for index, entry in enumerate(self._entries)
                if entry.automatic_retries < self._max_retries
                and entry.attempts
                and self._terminal_failure(entry.attempts[-1])
                and entry.attempts[-1].status == Job.Status.FAILED
            ]
            if not retry:
                break
            self._submit_entries(retry, automatic=True)
            self._collect(retry, max_workers)
        missing = [index for index, entry in enumerate(self._entries) if entry.result is None]
        if missing:
            shown = missing[:10]
            details = ", ".join(f"{i} ({len(self._entries[i].attempts)} attempts)" for i in shown)
            if len(missing) > len(shown):
                details += ", ..."
            first = next(
                (
                    entry.attempts[-1].failures[-1].cause
                    for i in missing
                    if (entry := self._entries[i]).attempts and entry.attempts[-1].failures
                ),
                None,
            )
            msg = f"{len(missing)} batch entries have no result: {details}."
            msg += "".join(self._unknown_outcomes(shown))
            if first is not None:
                msg += f" First failure: {first}"
            raise self._execution_error(msg) from first

    def _unknown_outcomes(self, indices: Sequence[int]) -> Iterator[str]:
        """Report shared job failures without attributing them to individual programs.

        Yields:
            One diagnostic per shared job with unreported program outcomes.
        """
        groups: dict[int, list[JobAttempt[_Result]]] = {}
        for index in indices:
            attempts = self._entries[index].attempts
            if not attempts:
                continue
            attempt = attempts[-1]
            if attempt.status is None and attempt.job_status in {Job.Status.FAILED, Job.Status.CANCELED}:
                groups.setdefault(id(attempt.handle), []).append(attempt)

        for group in groups.values():
            attempt = group[0]
            assert attempt.handle is not None
            assert attempt.job_status is not None
            label = "job"
            # A provider may fail to supply the ID of an unsuccessful job.
            with suppress(Exception):
                if job_id := attempt.handle.id:
                    label = f"job {job_id!r}"
            programs = [item.program_index for item in group]
            yield f" QDMI {label} {attempt.job_status.name} with unknown outcomes for programs {programs}."

    def resubmit(self, indices: Sequence[int], *, allow_unknown: bool = False) -> Self:
        """Replace failed or cancelled entries, retaining earlier attempts.

        Unknown outcomes require ``allow_unknown=True`` and may duplicate work.
        Use :meth:`submit` for entries that have never been submitted.

        Returns:
            This job with the new attempts recorded.

        Raises:
            ValueError: If indices are invalid or replacement could duplicate active work.
        """
        selected = self._validate_indices(indices)
        if any(not self._entries[index].attempts for index in selected):
            msg = "Selected entries have not been attempted; use submit() for their first submission."
            raise ValueError(msg)
        for group in self._job_groups(selected):
            self._refresh_group(group)
        for index in selected:
            attempt = self._entries[index].attempts[-1]
            status = attempt.status
            if status in {Job.Status.FAILED, Job.Status.CANCELED}:
                continue
            if status is not None or not allow_unknown:
                msg = f"Cannot replace entry {index}: status {status}; unknown outcomes require allow_unknown=True."
                raise ValueError(msg)
        self._submit_entries(selected)
        return self

    def cancel(self) -> bool:
        """Disable automatic replacements and attempt every explicit cancellation.

        Returns:
            Whether all known handles accepted cancellation and no admission is uncertain.
        """
        self._cancelled = True
        success = True
        groups: dict[int, list[tuple[int, int]]] = {}
        for index, entry in enumerate(self._entries):
            for position, attempt in enumerate(entry.attempts):
                if attempt.status in _TERMINAL or id(attempt.handle) in self._finished_jobs:
                    continue
                if attempt.handle is None:
                    success = False
                    continue
                groups.setdefault(id(attempt.handle), []).append((index, position))
        for group in groups.values():
            index, position = group[0]
            handle = self._entries[index].attempts[position].handle
            assert handle is not None
            try:
                handle.cancel()
            except Exception as exc:  # ruff:ignore[catch-exception-or-base-exception] Attempt the remaining explicit cancellations.
                for index, position in group:
                    self._record_failure(index, FailureStage.CANCELLATION, exc, position)
                success = False
        return success
