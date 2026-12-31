# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Recovery contracts shared by the two QDMI adapters."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from threading import Barrier, Event, Timer, get_ident
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest
from typing_extensions import override

from mqt.core.plugins.qdmi_batch import Batch, BatchEntry, FailureStage
from mqt.core.qdmi import Job

if TYPE_CHECKING:
    from collections.abc import Sequence


class StringBatch(Batch[str]):
    """Exercise recovery with one string result per program."""

    @override
    def _readout(self, index: int, job: Job, program_index: int) -> str:
        return job.get_shots(program_index)[0]

    @override
    def _submission_error(self, message: str) -> RuntimeError:
        return RuntimeError(message)

    _execution_error = _submission_error

    def result(self) -> None:
        """Run automatic recovery and raise any remaining error."""
        self._complete()


class BatchFixture(StringBatch):
    """Three entries with independently controllable provider outcomes."""

    def __init__(self, max_retries: int = 3, *, native: bool = False, collection_threads: int = 1) -> None:
        """Build a batch with a bounded replacement count and recorded submissions."""
        self.submitted: list[int] = []
        self.native_calls: list[list[int]] = []
        self.native = native
        self.jobs: list[Mock] = []
        self.error_at: int | None = None
        self.submission_error: BaseException = RuntimeError("admission failed")
        self.status = Job.Status.DONE
        super().__init__(
            [BatchEntry(i) for i in range(3)],
            group_by=[0, 0, 0] if native else None,
            max_retries=max_retries,
            collection_threads=collection_threads,
        )

    @override
    def _supports_programs(self, indices: Sequence[int]) -> bool:
        return self.native

    def statuses(self) -> tuple[Job.Status | None, ...]:
        """Return program statuses without waiting."""
        return self._statuses()

    @override
    def _submit_programs(self, indices: Sequence[int]) -> Job | None:
        """Return a handle with configurable status and result behavior.

        Multi-program jobs are recorded natively, or declined before submission.
        """
        if len(indices) == 1:
            self.submitted.append(indices[0])
            if len(self.submitted) == self.error_at:
                raise self.submission_error
            return self._job(indices)
        self.native_calls.append(list(indices))
        if not self.native:
            return None
        self.submitted.extend(indices)
        if self.error_at is not None:
            raise self.submission_error
        return self._job(indices)

    def _job(self, indices: Sequence[int]) -> Job:
        job = Mock()
        job.get_program_status.return_value = None
        job.check.return_value = self.status
        job.wait.return_value = True
        job.get_shots.side_effect = lambda program_index=0: [str(indices[program_index])]
        self.jobs.append(job)
        return cast("Job", job)


@pytest.mark.parametrize("max_retries", [0, 1, 3])
def test_retry_allowance_survives_collection_and_manual_replacements(max_retries: int) -> None:
    """A batch lifetime bounds automatic replacements even after manual recovery."""
    fixture = BatchFixture(max_retries)
    fixture.status = Job.Status.FAILED
    fixture.submit()
    snapshot = fixture.entries
    for _ in range(2):
        with pytest.raises(RuntimeError, match="3 batch entries"):
            fixture.result()
    assert fixture.submitted == [0, 1, 2] * (1 + max_retries)
    assert all(entry.automatic_retries == max_retries for entry in fixture.entries)
    assert len(snapshot[0].attempts) == 1
    with pytest.raises(FrozenInstanceError):
        snapshot[0].input_index = 99  # ty: ignore[invalid-assignment] Verify the runtime immutability contract.
    assert fixture.resubmit([1]) is fixture
    with pytest.raises(RuntimeError):
        fixture.result()
    assert fixture.submitted == [0, 1, 2] * (1 + max_retries) + [1]
    assert fixture.entries[1].automatic_retries == max_retries
    for job in fixture.jobs:
        job.cancel.assert_not_called()


def test_collect_first_and_retry_only_failed_entries() -> None:
    """Collect siblings before replacement and reuse successful results."""
    fixture = BatchFixture(native=True, collection_threads=8)
    fixture.submit([0, 1])
    fixture.submit([2])
    shared, other = fixture.jobs
    shared.check.return_value = Job.Status.FAILED
    shared.get_program_status.side_effect = [Job.Status.FAILED, Job.Status.DONE]
    fixture.collect()
    shared.wait.assert_called_once()
    other.wait.assert_called_once()
    shared.get_shots.assert_called_once_with(1)
    assert fixture.submitted == [0, 1, 2]
    assert [entry.result for entry in fixture.entries] == [None, "1", "2"]
    fixture.result()
    fixture.result()
    assert fixture.submitted == [0, 1, 2, 0]
    assert [entry.result for entry in fixture.entries] == ["0", "1", "2"]
    assert len(fixture.entries[0].attempts) == 2
    assert fixture.entries[0].attempts[0].status == Job.Status.FAILED
    for job in fixture.jobs[1:]:
        job.get_shots.assert_called_once()


@pytest.mark.parametrize("failure", ["cancelled", "running", "timeout", "status", "read"])
def test_uncertain_or_completed_jobs_are_never_automatically_replaced(failure: str) -> None:
    """Cancellation, uncertain status, timeouts, and read failures require explicit recovery."""
    fixture = BatchFixture()
    fixture.submit()
    handle = fixture.jobs[0]
    cause = RuntimeError("provider unavailable")
    if failure == "cancelled":
        handle.check.return_value = Job.Status.CANCELED
    elif failure == "running":
        handle.check.return_value = Job.Status.RUNNING
    elif failure == "timeout":
        handle.check.return_value = Job.Status.RUNNING
        handle.wait.return_value = False
    elif failure == "status":
        handle.check.side_effect = cause
    else:
        handle.get_shots.side_effect = cause
    with pytest.raises(RuntimeError) as caught:
        fixture.result()
    assert fixture.submitted == [0, 1, 2]
    assert [entry.result for entry in fixture.entries] == [None, "1", "2"]
    if failure in {"read", "status"}:
        assert caught.value.__cause__ is cause
    if failure == "read":
        handle.check.side_effect = cause
        with pytest.raises(ValueError, match="Cannot replace"):
            fixture.resubmit([0], allow_unknown=True)
    if failure == "timeout":
        assert isinstance(fixture.entries[0].attempts[-1].failures[-1].cause, TimeoutError)
    for job in fixture.jobs:
        job.cancel.assert_not_called()


def test_read_recovery_retains_all_causes_and_successes() -> None:
    """Read failures aggregate without hiding later successes, then recover on the same handles."""
    fixture = BatchFixture()
    fixture.submit()
    causes = [RuntimeError("first"), RuntimeError("second")]
    for handle, cause in zip(fixture.jobs, causes, strict=False):
        handle.get_shots.side_effect = [cause, ["recovered"]]
    with pytest.raises(RuntimeError, match="2 batch entries") as caught:
        fixture.result()
    assert caught.value.__cause__ is causes[0]
    assert fixture.entries[2].result == "2"
    fixture.result()
    assert fixture.submitted == [0, 1, 2]
    assert [entry.result for entry in fixture.entries] == ["recovered", "recovered", "2"]
    assert [entry.attempts[0].failures[0].cause for entry in fixture.entries[:2]] == causes
    fixture.jobs[2].get_shots.assert_called_once()


@pytest.mark.parametrize("interrupted", [False, True])
def test_partial_submission_preserves_unknown_and_untouched_entries(*, interrupted: bool) -> None:
    """Keep accepted handles separate from uncertain and untouched inputs."""
    fixture = BatchFixture()
    fixture.error_at = 2
    if interrupted:
        fixture.submission_error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt if interrupted else RuntimeError):
        fixture.submit()
    assert len(fixture.jobs) == 1
    fixture.collect()
    assert fixture.entries[0].result == "0"
    assert fixture.entries[1].attempts[0].handle is None
    failure = fixture.entries[1].attempts[0].failures[0]
    assert failure.cause is fixture.submission_error
    assert failure.stage is FailureStage.SUBMISSION
    assert failure.stage == "submission"
    assert not fixture.entries[2].attempts
    with pytest.raises(ValueError, match="use submit"):
        fixture.resubmit([1, 2])
    assert fixture.submitted == [0, 1]
    fixture.submit()
    assert fixture.submitted == [0, 1, 2]
    with pytest.raises(ValueError, match="use resubmit"):
        fixture.submit([1])
    fixture.resubmit([1], allow_unknown=True)
    fixture.result()
    assert fixture.submitted == [0, 1, 2, 1]
    assert len(fixture.entries[1].attempts) == 2
    fixture.jobs[0].cancel.assert_not_called()


def test_failed_replacement_preserves_attempts_and_stops_admission() -> None:
    """A replacement submission failure preserves earlier replacements and stops new ones."""
    fixture = BatchFixture()
    fixture.status = Job.Status.FAILED
    fixture.submit()
    fixture.error_at = 5
    fixture.status = Job.Status.DONE
    with pytest.raises(RuntimeError, match="admission failed"):
        fixture.result()
    assert fixture.submitted == [0, 1, 2, 0, 1]
    assert [entry.automatic_retries for entry in fixture.entries] == [1, 1, 0]
    fixture.collect()
    assert fixture.entries[0].result == "0"
    assert fixture.entries[1].attempts[-1].handle is None
    for job in fixture.jobs:
        job.cancel.assert_not_called()


def test_interrupt_stops_collection_but_keeps_batch_recoverable() -> None:
    """Interruption leaves collected results and unvisited handles available."""
    fixture = BatchFixture()
    fixture.submit()
    fixture.jobs[1].check.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        fixture.result()
    assert fixture.entries[0].result == "0"
    fixture.jobs[2].check.assert_not_called()
    fixture.jobs[1].check.side_effect = None
    fixture.result()
    assert fixture.submitted == [0, 1, 2]
    assert [entry.result for entry in fixture.entries] == ["0", "1", "2"]


def test_explicit_cancel_disables_automatic_replacements() -> None:
    """Cancellation attempts every handle and prevents subsequent automatic replacement."""
    fixture = BatchFixture()
    fixture.status = Job.Status.FAILED
    fixture.submit()
    failure = RuntimeError("cancel failed")
    fixture.jobs[0].cancel.side_effect = failure
    assert fixture.cancel() is False
    for handle in fixture.jobs:
        handle.cancel.assert_called_once()
    with pytest.raises(RuntimeError):
        fixture.result()
    assert fixture.submitted == [0, 1, 2]
    assert fixture.entries[0].attempts[0].failures[0].cause is failure


@pytest.mark.parametrize(
    ("method", "indices"),
    [("submit", [0, 0]), ("resubmit", [0, -1]), ("submit", [0, 3])],
)
def test_validate_entire_selection_before_submitting(indices: list[int], method: str) -> None:
    """Invalid or duplicate indices must not admit any replacement."""
    fixture = BatchFixture()
    with pytest.raises(ValueError, match="distinct valid"):
        getattr(fixture, method)(indices)
    assert not fixture.submitted


def test_submit_only_admits_untouched_entries() -> None:
    """Initial submission and resumption never replace an existing attempt."""
    fixture = BatchFixture()
    fixture.submit([1])
    with pytest.raises(ValueError, match="use resubmit"):
        fixture.submit([0, 1])
    with pytest.raises(ValueError, match="use submit"):
        fixture.resubmit([0], allow_unknown=True)
    assert fixture.submitted == [1]
    fixture.submit()
    fixture.submit()
    fixture.submit([])
    fixture.result()
    assert fixture.submitted == [1, 0, 2]
    assert [entry.result for entry in fixture.entries] == ["0", "1", "2"]


def test_other_retries_do_not_repeat_unrelated_result_reads() -> None:
    """A failed task must not turn another task's read error into an automatic read loop."""
    fixture = BatchFixture()
    fixture.submit()
    fixture.jobs[0].check.return_value = Job.Status.FAILED
    fixture.jobs[1].get_shots.side_effect = RuntimeError("read unavailable")
    with pytest.raises(RuntimeError, match="read unavailable"):
        fixture.result()
    assert fixture.submitted == [0, 1, 2, 0]
    fixture.jobs[1].get_shots.assert_called_once()
    fixture.jobs[2].get_shots.assert_called_once()


def test_cancel_skips_confirmed_terminal_attempts() -> None:
    """Cancel an outstanding replacement without sending requests for finished attempts."""
    fixture = BatchFixture()
    fixture.submit()
    fixture.jobs[0].check.return_value = Job.Status.FAILED
    fixture.collect()
    fixture.resubmit([0])
    assert fixture.cancel() is True
    for handle in fixture.jobs[:3]:
        handle.cancel.assert_not_called()
    fixture.jobs[3].cancel.assert_called_once()


@pytest.mark.parametrize("unsupported", [False, True])
def test_native_group_or_single_fallback_preserves_attempts(*, unsupported: bool) -> None:
    """A rejected setter has no attempt or budget; accepted lists share one handle."""
    fixture = BatchFixture(native=True)
    fixture.native = not unsupported
    fixture.submit()
    fixture.result()
    assert fixture.native_calls == ([[0, 1, 2], [0, 1]] if unsupported else [[0, 1, 2]])
    assert fixture.submitted == [0, 1, 2]
    assert [entry.result for entry in fixture.entries] == ["0", "1", "2"]
    assert all(len(entry.attempts) == 1 and entry.automatic_retries == 0 for entry in fixture.entries)
    assert [entry.attempts[0].program_index for entry in fixture.entries] == ([0, 0, 0] if unsupported else [0, 1, 2])
    assert len(fixture.jobs) == (3 if unsupported else 1)
    for job in fixture.jobs:
        job.wait.assert_called_once()
        job.check.assert_called_once()


def test_native_partial_failure_retries_only_failed_programs() -> None:
    """A failed aggregate retains successful siblings and remaps replacement indices."""
    fixture = BatchFixture(native=True)
    fixture.submit()
    shared = fixture.jobs[0]
    shared.check.return_value = Job.Status.FAILED
    outcomes = shared.get_program_status
    outcomes.side_effect = [Job.Status.FAILED, Job.Status.DONE, Job.Status.FAILED]
    fixture.result()
    assert fixture.native_calls == [[0, 1, 2], [0, 2]]
    assert fixture.submitted == [0, 1, 2, 0, 2]
    assert [entry.result for entry in fixture.entries] == ["0", "1", "2"]
    assert [entry.attempts[-1].program_index for entry in fixture.entries] == [0, 1, 1]
    assert [entry.automatic_retries for entry in fixture.entries] == [1, 0, 1]
    shared.get_shots.assert_called_once_with(1)
    shared.check.assert_called_once()
    shared.wait.assert_called_once()
    assert outcomes.call_count == 3
    assert fixture.statuses() == (Job.Status.DONE,) * 3
    shared.check.assert_called_once()


@pytest.mark.parametrize("stage", ["outcomes", "result"])
def test_native_read_failure_never_replaces_execution(stage: str) -> None:
    """A failed status artifact or result download is retried on its original handle."""
    fixture = BatchFixture(native=True)
    fixture.submit()
    shared = fixture.jobs[0]
    cause = RuntimeError("download unavailable")
    if stage == "outcomes":
        shared.check.return_value = Job.Status.FAILED
        shared.get_program_status.side_effect = [cause, Job.Status.DONE, Job.Status.DONE, Job.Status.DONE]
    else:
        shared.get_shots.side_effect = [cause, ["1"], ["2"], ["0"]]
    with pytest.raises(RuntimeError, match="download unavailable"):
        fixture.result()
    assert fixture.native_calls == [[0, 1, 2]]
    assert fixture.submitted == [0, 1, 2]
    if stage == "result":
        assert [entry.result for entry in fixture.entries] == [None, "1", "2"]
    fixture.result()
    assert [entry.result for entry in fixture.entries] == ["0", "1", "2"]
    assert fixture.native_calls == [[0, 1, 2]]
    shared.check.assert_called_once()


def test_later_native_status_read_failure_keeps_confirmed_siblings() -> None:
    """A failed status download cannot erase earlier or later successful programs."""
    fixture = BatchFixture(native=True)
    fixture.submit()
    shared = fixture.jobs[0]
    shared.id = "job-42"
    shared.check.return_value = Job.Status.RUNNING
    assert fixture.statuses() == (Job.Status.RUNNING,) * 3
    shared.check.return_value = Job.Status.FAILED
    cause = RuntimeError("status unavailable")
    shared.get_program_status.side_effect = [Job.Status.DONE, cause, Job.Status.DONE, cause, Job.Status.DONE]

    with pytest.raises(RuntimeError, match="status unavailable") as caught:
        fixture.result()
    assert caught.value.__cause__ is cause
    assert all(entry.attempts[-1].job_status == Job.Status.FAILED for entry in fixture.entries)
    assert "job 'job-42' FAILED with unknown outcomes for programs [1]" in str(caught.value)
    assert [entry.result for entry in fixture.entries] == ["0", None, "2"]
    assert [entry.attempts[-1].status for entry in fixture.entries] == [
        Job.Status.DONE,
        None,
        Job.Status.DONE,
    ]
    assert fixture.submitted == [0, 1, 2]

    with pytest.raises(RuntimeError, match="status unavailable"):
        fixture.statuses()
    fixture.result()
    assert shared.check.call_count == 2
    assert [entry.result for entry in fixture.entries] == ["0", "1", "2"]
    assert fixture.submitted == [0, 1, 2]


def test_uncertain_native_admission_has_no_single_fallback() -> None:
    """A native submission error marks all selected programs uncertain without replay."""
    fixture = BatchFixture(native=True)
    fixture.error_at = 1
    with pytest.raises(RuntimeError, match="admission failed"):
        fixture.submit()
    assert not fixture.jobs
    assert fixture.submitted == [0, 1, 2]
    assert all(entry.attempts[0].handle is None for entry in fixture.entries)
    with pytest.raises(ValueError, match="allow_unknown"):
        fixture.resubmit([0, 1])
    assert not fixture.cancel()
    fixture.error_at = None
    fixture.resubmit([0, 1], allow_unknown=True)
    assert fixture.native_calls == [[0, 1, 2], [0, 1]]


def test_shared_cancel_and_individual_status_before_manual_replacement() -> None:
    """Cancellation visits a shared handle once; a failed sibling cannot replace a success."""
    fixture = BatchFixture(native=True)
    fixture.submit()
    shared = fixture.jobs[0]
    cause = RuntimeError("cancellation unavailable")
    shared.cancel.side_effect = cause
    assert not fixture.cancel()
    shared.cancel.assert_called_once()
    assert all(entry.attempts[0].failures[-1].cause is cause for entry in fixture.entries)
    shared.check.return_value = Job.Status.FAILED
    shared.get_program_status.side_effect = lambda index: [Job.Status.DONE, Job.Status.CANCELED, Job.Status.FAILED][
        index
    ]
    with pytest.raises(ValueError, match="Cannot replace"):
        fixture.resubmit([0, 2])
    assert fixture.cancel()
    shared.cancel.assert_called_once()
    fixture.resubmit([1, 2])
    assert fixture.native_calls == [[0, 1, 2], [1, 2]]
    shared.check.assert_called_once()


def test_running_native_job_does_not_require_final_outcomes() -> None:
    """Unavailable final artifacts cannot turn confirmed active work into uncertainty."""
    fixture = BatchFixture(native=True)
    fixture.submit()
    shared = fixture.jobs[0]
    shared.check.return_value = Job.Status.RUNNING
    outcomes = shared.get_program_status
    outcomes.side_effect = RuntimeError("outcomes not ready")
    with pytest.raises(ValueError, match="Cannot replace"):
        fixture.resubmit([0, 1], allow_unknown=True)
    assert fixture.submitted == [0, 1, 2]
    assert fixture.statuses() == (Job.Status.RUNNING,) * 3
    outcomes.assert_not_called()


class LimitedDevice(StringBatch):
    """A device that accepts only jobs within a program-count window, like a total-shot window."""

    def __init__(self, count: int, low: int, high: int, *, probe: bool = True, collection_threads: int = 1) -> None:
        """Build one group of entries and record probes, declines, and accepted jobs."""
        self.low = low
        self.high = high
        self.probes: list[int] = []
        self.declined: list[list[int]] = []
        self.jobs: list[list[int]] = []
        self.status = Job.Status.DONE
        self.probe_error: Exception | None = None
        self.probe = probe
        super().__init__(
            [BatchEntry(i) for i in range(count)],
            group_by=[0] * count,
            max_retries=0,
            collection_threads=collection_threads,
        )

    @override
    def _supports_programs(self, indices: Sequence[int]) -> bool:
        if not self.probe:
            return False
        self.probes.append(len(indices))
        if self.probe_error is not None:
            raise self.probe_error
        return self.low <= len(indices) <= self.high

    @override
    def _submit_programs(self, indices: Sequence[int]) -> Job | None:
        """Accept a job within the window, or decline it before submission.

        Returns:
            The accepted job, or None if the device declines the count.
        """
        if not self.low <= len(indices) <= self.high:
            self.declined.append(list(indices))
            return None
        self.jobs.append(list(indices))
        job = Mock()
        job.get_program_status.return_value = self.status
        job.check.return_value = self.status
        job.wait.return_value = True
        job.get_shots.side_effect = lambda program_index=0: [str(indices[program_index])]
        return cast("Job", job)


def test_concurrent_collection_groups_by_job() -> None:
    """Overlap eight jobs at a time while reading each job on a single worker."""
    barrier = Barrier(8, timeout=5)
    workers: dict[int, int] = {}

    class ConcurrentDevice(LimitedDevice):
        @override
        def _readout(self, index: int, job: Job, program_index: int) -> str:
            if program_index == 0:
                workers[id(job)] = get_ident()
                barrier.wait()
            assert workers[id(job)] == get_ident()
            return super()._readout(index, job, program_index)

    device = ConcurrentDevice(32, 1, 2, collection_threads=8)
    device.submit()
    entries = device.collect()
    assert [entry.result for entry in entries] == [str(i) for i in range(32)]
    assert len(workers) == 16
    assert len(set(workers.values())) == 8


def test_replacement_waits_for_interrupted_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep workers left by a second interruption from changing replacement attempts."""
    fixture = BatchFixture(collection_threads=2)
    fixture.submit([0, 1])
    interrupted, active = fixture.jobs
    both_waiting = Barrier(2, timeout=5)
    finish = Event()

    def interrupt() -> bool:
        both_waiting.wait()
        raise KeyboardInterrupt

    interrupted.wait.side_effect = interrupt
    active.wait.side_effect = lambda: (both_waiting.wait(), finish.wait(5))[1]
    with monkeypatch.context() as patch:
        # Interrupt the wait for active workers as well.
        patch.setattr(ThreadPoolExecutor, "__exit__", Mock(side_effect=KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            fixture.collect()
    for job in (interrupted, active):
        job.check.return_value = Job.Status.CANCELED
    Timer(0.1, finish.set).start()
    fixture.resubmit([0, 1])
    assert finish.is_set()
    active.wait.assert_called_once()
    assert [entry.result for entry in fixture.collect()] == ["0", "1", None]


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_invalid_thread_limit(threads: int) -> None:
    """Reject invalid thread limits before preparing a batch."""
    with pytest.raises(ValueError, match="collection_threads"):
        BatchFixture(collection_threads=threads)


@pytest.mark.parametrize(
    ("count", "low", "high", "probe", "sizes"),
    [
        (128, 1, 100, True, [64, 64]),
        (250, 1, 100, True, [84, 83, 83]),
        (250, 1, 100, False, [63, 62, 63, 62]),
        (70, 10, 30, True, [24, 23, 23]),
    ],
)
def test_declined_group_is_split_in_input_order(
    count: int, low: int, high: int, *, probe: bool, sizes: list[int]
) -> None:
    """Fit contiguous groups to the count limit, or halve a declined group without a check."""
    device = LimitedDevice(count, low, high, probe=probe)
    device.submit()
    device.result()
    assert [len(job) for job in device.jobs] == sizes
    assert [index for job in device.jobs for index in job] == list(range(count))
    assert device.declined[0] == list(range(count))
    if probe:
        assert len(device.declined) == 1
        assert len(device.probes) <= count.bit_length()
    entries = device.entries
    assert [entry.result for entry in entries] == [str(i) for i in range(count)]
    assert [entry.attempts[0].program_index for entry in entries] == [i for size in sizes for i in range(size)]
    assert all(len(entry.attempts) == 1 and entry.automatic_retries == 0 for entry in entries)


def test_resubmission_reuses_the_accepted_count() -> None:
    """Split a nonconsecutive replacement with the cached count and remap its program indices."""
    device = LimitedDevice(10, 1, 4)
    device.status = Job.Status.FAILED
    device.submit()
    device.collect()
    assert device.jobs == [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]
    probes = len(device.probes)
    device.status = Job.Status.DONE
    device.resubmit([0, 2, 3, 5, 7, 9])
    assert device.jobs[3:] == [[0, 2, 3], [5, 7, 9]]
    assert len(device.probes) == probes
    assert len(device.declined) == 1
    entries = device.collect()
    assert [entry.attempts[-1].program_index for entry in entries] == [0, 1, 1, 2, 0, 0, 2, 1, 1, 2]
    assert [entry.result for entry in entries] == ["0", None, "2", "3", None, "5", None, "7", None, "9"]


def test_failed_support_check_admits_nothing() -> None:
    """A failed check raises the submission error and leaves the declined group resumable."""
    device = LimitedDevice(3, 1, 2)
    device.probe_error = RuntimeError("check unavailable")
    with pytest.raises(RuntimeError, match="check unavailable") as caught:
        device.submit()
    assert caught.value.__cause__ is device.probe_error
    assert not any(entry.attempts for entry in device.entries)
    device.probe_error = None
    device.submit()
    assert device.jobs == [[0, 1], [2]]


def test_declined_single_program_can_be_submitted_again() -> None:
    """A definitive refusal leaves a program available for first submission."""
    device = LimitedDevice(1, 2, 2, probe=False)
    with pytest.raises(RuntimeError, match="declined the program before submission"):
        device.submit()
    assert not device.entries[0].attempts
    device.low = 1
    device.submit()
    device.result()
    assert device.entries[0].result == "0"
    assert device.cancel()
