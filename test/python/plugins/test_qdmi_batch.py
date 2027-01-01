# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""The native QDMI batch used by both SDKs."""

from __future__ import annotations

import gc
from threading import Barrier

import pytest

from mqt.core.mlir import CompiledProgram, compile_program
from mqt.core.mlir._qdmi import Context  # ruff: ignore[import-private-name] Test the SDK execution context directly.
from mqt.core.qdmi import Batch, Job, open_ddsim_device


def prepare() -> tuple[Context, CompiledProgram]:
    """Compile a one-bit program for DDSIM.

    Returns:
        An execution context and a compatible program.
    """
    context = Context(open_ddsim_device(1))
    program = compile_program("OPENQASM 3; qubit q; bit c; c = measure q;", target=context.environment)
    assert isinstance(program, CompiledProgram)
    return context, program


def test_native_batch_lifetime() -> None:
    """The batch retains immutable inputs and a borrowed job keeps the batch alive."""
    context, program = prepare()
    programs = [program, program]
    with pytest.raises(TypeError):
        context.batch(programs, 3)  # ty: ignore[invalid-argument-type] Mutable owners cannot ensure lifetime.
    with pytest.raises(TypeError, match="compiled program"):
        context.batch((None,), 3)  # ty: ignore[invalid-argument-type] Local results have no device input.
    batch = context.batch(tuple(programs), 3)
    programs.clear()
    del program, context
    gc.collect()
    assert isinstance(batch, Batch)
    assert len(batch) == 2
    batch.submit()
    batch.wait()
    assert batch.check() == Job.Status.DONE
    assert batch.num_jobs == 1
    assert batch.inputs(0) == [0, 1]
    handle = batch.job(0)
    snapshot = batch.attempts(1)[0]
    del batch
    gc.collect()
    assert snapshot.job_index == 0
    assert snapshot.program_index == 1
    assert isinstance(handle, Job)
    assert handle.get_counts(1) == {"0": 3}


def test_selection_before_submission() -> None:
    """Check all requested entries before admitting any program."""
    context, program = prepare()
    for counts in ([1], [1, 2]):
        with pytest.raises(ValueError, match="shot count"):
            context.batch((program, program, program), counts)
    batch = context.batch((program,) * 3, 5)
    for indices in ([0, 0], [1, 3]):
        with pytest.raises(ValueError, match="indices"):
            batch.submit(indices)
    assert batch.num_jobs == 0
    batch.submit([2])
    with pytest.raises(ValueError, match="attempted"):
        batch.submit([0, 2])
    assert not batch.attempts(0)
    batch.collect(lambda *_: True, complete=False)
    assert batch.check() == Job.Status.CREATED
    with pytest.raises(ValueError, match="Cannot replace"):
        batch.resubmit([2], allow_unknown=True)
    batch.submit()
    batch.wait()
    assert batch.num_jobs == 2
    assert batch.cancel()


def test_collect_by_job() -> None:
    """Run distinct jobs concurrently and repeat only a failed read."""
    context, program = prepare()
    batch = context.batch((program,) * 4, [1, 2, 1, 2], max_retries=2)
    batch.submit()
    assert batch.num_jobs == 2
    barrier = Barrier(2, timeout=10)
    calls: list[list[int]] = [[], []]

    def read(index: int, job: Job, offset: int) -> bool:
        calls[index % 2].append(index)
        if offset == 0:
            barrier.wait()
        assert job.get_counts(offset) == {"0": 1 + index % 2}
        return index != 2 or calls[0].count(2) > 1

    with pytest.raises(RuntimeError, match="decode"):
        batch.collect(read, 2)
    assert calls == [[0, 2], [1, 3]]
    batch.collect(read)
    batch.collect(read)
    assert calls == [[0, 2, 2], [1, 3]]
    assert batch.num_jobs == 2


@pytest.mark.parametrize("workers", [1, 2])
def test_interrupt_keeps_accepted_jobs(workers: int) -> None:
    """Reraise interrupts on the calling thread and preserve accepted jobs."""
    context, program = prepare()
    batch = context.batch((program, program), [1, 2])
    batch.submit()

    def interrupt(*_args: object) -> bool:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        batch.collect(interrupt, workers)
    batch.collect(lambda *_: True)
    assert batch.num_jobs == 2
