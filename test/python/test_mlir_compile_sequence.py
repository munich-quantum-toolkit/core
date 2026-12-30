# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Iterable input, ownership, and return types of the compiler convenience API."""

from __future__ import annotations

from collections import UserList
from typing import TYPE_CHECKING, assert_type, cast

import pytest
from typing_extensions import override

from mqt.core.mlir import (
    CompiledProgram,
    CompilerTarget,
    JeffProgram,
    OpenQASMProgram,
    OutputFormat,
    QCOProgram,
    QCProgram,
    QIRProgram,
    compile_program,
    sample,
    submit_program,
)
from mqt.core.qdmi import open_ddsim_device

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

ZERO = "OPENQASM 3.0; qubit q; bit c = measure q;"
ONE = 'OPENQASM 3.0; include "stdgates.inc"; qubit q; x q; bit c = measure q;'


@pytest.mark.parametrize("sources", [[], (ZERO,), UserList([ZERO, ONE])])
def test_compile_sequence(sources: Sequence[str]) -> None:
    """Compile generic sequences into ordered lists, including empty and singleton inputs."""
    result = compile_program(sources, output=OutputFormat.QCO_OPTIMIZED)
    assert_type(result, list[QCOProgram])
    assert isinstance(result, list)
    assert [sample(program, shots=1) for program in result] == [{"0": 1}, {"1": 1}][: len(sources)]


@pytest.mark.parametrize("as_paths", [False, True])
def test_sequence_infers_each_source_format(tmp_path: Path, *, as_paths: bool) -> None:
    """One Python input kind can contain different source formats."""
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    sources = [ZERO, QCProgram.from_openqasm_str(ONE).ir]
    if as_paths:
        paths = [tmp_path / "zero.qasm", tmp_path / "one.mlir"]
        for path, source in zip(paths, sources, strict=True):
            path.write_text(source)
        outputs = compile_program(paths, target=target)
    else:
        outputs = compile_program(sources, target=target)
    assert_type(outputs, list[QCProgram | QCOProgram | JeffProgram | OpenQASMProgram | QIRProgram])
    assert isinstance(outputs[0], OpenQASMProgram)
    assert isinstance(outputs[1], QCProgram)
    assert sample(outputs[0], shots=1) == {"0": 1}
    # The QC result must remain exportable independently of the first program's OpenQASM version.
    assert sample(outputs[1].to_openqasm2(), shots=1) == {"1": 1}


def test_iterator_for_device() -> None:
    """Compile an iterator to device payloads and execute each result."""
    device = open_ddsim_device(1)
    compiled = compile_program(iter((ZERO, ONE)), target=device)
    assert_type(compiled, list[CompiledProgram])
    results = []
    for program in compiled:
        job = submit_program(program, target=device, num_shots=1)
        job.wait()
        results.append(job.get_counts())
    assert results == [{"0": 1}, {"1": 1}]


@pytest.mark.parametrize("copy", [False, True])
def test_sequence_consumption(*, copy: bool) -> None:
    """Keep scalar ownership semantics for every typed input."""
    inputs = [QCProgram.from_openqasm_str(source) for source in (ZERO, ONE)]
    result = compile_program(inputs, copy=copy)
    assert_type(result, list[QCProgram])
    assert [program.is_valid for program in inputs] == [copy, copy]
    assert [sample(program, shots=1) for program in result] == [{"0": 1}, {"1": 1}]


@pytest.mark.parametrize("copy", [False, True])
def test_sequence_failure(*, copy: bool) -> None:
    """Report the earliest error and preserve all inputs on request."""
    inputs = [
        QCProgram.from_openqasm_str(ZERO),
        QCProgram.from_openqasm_str("OPENQASM 3.0; qubit[3] q; bit[3] c = measure q;"),
        QCProgram.from_openqasm_str("OPENQASM 3.0; qubit[4] q; bit[4] c = measure q;"),
        QCProgram.from_openqasm_str(ONE),
    ]
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    with pytest.raises(RuntimeError, match="requires 3 program qubits"):
        compile_program(inputs, target=target, copy=copy)
    if copy:
        assert all(program.is_valid for program in inputs)
    else:
        assert not inputs[0].is_valid
        assert not inputs[1].is_valid


def test_sequence_repeated_input() -> None:
    """A repeated program can be copied twice but consumed only once."""
    program = QCProgram.from_openqasm_str(ONE)
    sibling = program.copy()
    inputs = [program, program, sibling]
    assert len(compile_program(inputs, copy=True)) == 3
    with pytest.raises(RuntimeError, match="already been consumed"):
        compile_program(inputs)
    assert not program.is_valid
    assert sibling.is_valid


def test_mixed_input_formats() -> None:
    """Compile source, QC, QCO and typed QIR through the same pipeline."""
    qc = QCProgram.from_openqasm_str(ZERO)
    qco = compile_program(ONE, output=OutputFormat.QCO)
    qir = compile_program(ONE, output=OutputFormat.QIR_BASE)
    inputs = (qc, qco, ZERO, qir)
    defaults = compile_program(inputs, copy=True)
    assert [type(p) for p in defaults] == [QCProgram, QCOProgram, OpenQASMProgram, QIRProgram]
    result = compile_program(inputs, output=OutputFormat.OPENQASM3)
    assert_type(result, list[OpenQASMProgram])
    assert [sample(p, shots=1) for p in result] == [{"0": 1}, {"1": 1}] * 2
    assert not any(p.is_valid for p in (qc, qco, qir))


def test_sequence_checks_inputs_as_it_goes() -> None:
    """An unsupported later input does not prevent consuming earlier inputs."""
    first = QCProgram.from_openqasm_str(ZERO)
    last = first.copy()
    inputs = cast("Sequence[QCProgram]", [first, None, last])
    with pytest.raises(RuntimeError, match="NoneType"):
        compile_program(inputs)
    assert not first.is_valid
    assert last.is_valid


@pytest.mark.parametrize("list_subclass", [False, True])
def test_stream_consumes_programs_as_they_arrive(*, list_subclass: bool) -> None:
    """Compile one pass over the generator without materializing its inputs."""

    def programs() -> Iterator[QCProgram]:
        first = QCProgram.from_openqasm_str(ZERO)
        yield first
        assert not first.is_valid
        yield QCProgram.from_openqasm_str(ONE)

    stream = programs()

    class LazyList(list[QCProgram]):  # ruff:ignore[subclass-builtin] UserList would bypass the native list check.
        @override
        def __iter__(self) -> Iterator[QCProgram]:
            return stream

    source = LazyList() if list_subclass else stream
    result = compile_program(source)
    assert_type(result, list[QCProgram])
    assert [sample(program, shots=1) for program in result] == [{"0": 1}, {"1": 1}]
    assert compile_program(source) == []


def test_stream_failure_order() -> None:
    """Preserve producer errors unless an earlier input failed to compile."""

    def inputs(source: str) -> Iterator[str]:
        yield source
        msg = "missing program"
        raise LookupError(msg)

    with pytest.raises(LookupError, match="missing program"):
        compile_program(inputs(ZERO))
    with pytest.raises(RuntimeError, match="requires 3 program qubits"):
        compile_program(
            inputs("OPENQASM 3.0; qubit[3] q; bit[3] c = measure q;"),
            target=CompilerTarget(
                2,
                connectivity=CompilerTarget.Connectivity.all_to_all(),
                native_operations=CompilerTarget.NativeOperations.unrestricted(),
            ),
        )
