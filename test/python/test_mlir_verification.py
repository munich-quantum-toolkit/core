# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Public verification inputs, ownership and result evidence."""

from __future__ import annotations

from math import pi

import pytest

from mqt.core.dd import BasisStates
from mqt.core.mlir import (
    CompilationOptions,
    OutputFormat,
    QCProgram,
    VerificationMethod,
    VerificationRelation,
    VerificationVerdict,
    compile_program,
    verify,
)

QUBIT = 'OPENQASM 3; include "stdgates.inc"; qubit q;'


def test_verify_compiler_inputs() -> None:
    """Compare mixed formats and reuse both operands without consuming them."""
    qc = QCProgram.from_openqasm_str(QUBIT + "h q;")
    qco = qc.to_qco(copy=True)
    jeff = qco.to_jeff(copy=True)
    source = qc.to_openqasm3(copy=True)
    assert qc.verify(qco).verdict == VerificationVerdict.EQUIVALENT
    assert qco.verify(jeff).verdict == VerificationVerdict.EQUIVALENT
    assert jeff.verify(source).verdict == VerificationVerdict.EQUIVALENT
    assert source.verify(qc).verdict == VerificationVerdict.EQUIVALENT
    assert qc.is_valid
    assert qco.is_valid
    assert jeff.is_valid

    result = verify(qc, QUBIT + "h q; gphase(pi);")
    assert result.verdict == VerificationVerdict.EQUIVALENT_UP_TO_GLOBAL_PHASE
    assert result.distance == pytest.approx(0)
    assert result.diagnostic is None
    assert repr(result) == f"VerificationResult(verdict={result.verdict}, distance={result.distance!r})"
    with pytest.raises(TypeError, match="verdict"):
        bool(result)
    qco.to_qc()
    with pytest.raises(RuntimeError, match="consumed"):
        qc.verify(qco)


def test_verify_bound_inputs() -> None:
    """Only supplied parameter values and initialized wires restrict the comparison."""
    qc = QCProgram.from_openqasm_str('OPENQASM 3; include "stdgates.inc"; input float[64] theta; qubit q; p(theta) q;')
    assert qc.verify(QUBIT).verdict == VerificationVerdict.UNSUPPORTED
    bound = qc.bind_parameters({"theta": pi}, copy=True)
    result = bound.verify(QUBIT, method=VerificationMethod.SIMULATION)
    assert result.verdict == VerificationVerdict.NOT_EQUIVALENT
    assert result.distance is None
    witness = result.counterexample
    assert witness is not None
    assert witness.input == [BasisStates.plus]
    assert witness.lower_bound == pytest.approx(1)
    assert f"counterexample={witness!r}" in repr(result)
    assert "BasisStates.plus" in repr(witness)
    assert bound.verify(QUBIT, zero_inputs=[0]).verdict == VerificationVerdict.EQUIVALENT
    limited = bound.verify(QUBIT, max_steps=0)
    assert limited.verdict == VerificationVerdict.INCONCLUSIVE
    assert limited.diagnostic is not None
    assert "step limit" in limited.diagnostic
    assert f"diagnostic={limited.diagnostic!r}" in repr(limited)
    assert "\n" not in limited.diagnostic


def test_verify_symbolic_programs() -> None:
    """Check all angles through QC import, QCO optimization and the standalone API."""
    source = 'OPENQASM 3; include "stdgates.inc"; input float[64] theta; qubit q;'
    before = QCProgram.from_openqasm_str(source + "h q; rz(theta) q; h q;")
    after = compile_program(
        source + "rx(theta) q;", output=OutputFormat.QCO_OPTIMIZED, options=CompilationOptions(verify=True)
    )
    result = before.verify(after)
    assert result.verdict == VerificationVerdict.EQUIVALENT
    assert result.distance is None
    assert result.counterexample is None
    with pytest.raises(RuntimeError, match="default or zero tolerance"):
        compile_program(
            source + "rx(theta) q;",
            output=OutputFormat.QCO_OPTIMIZED,
            options=CompilationOptions(verify=True, verification_tolerance=1e-8),
        )

    other = source + "rz(theta) q;"
    for limited, reason in [
        (before.verify(other, max_zx_rewrites=0), "rewrite budget"),
        (before.verify(other, max_steps=1), "step limit"),
        (before.verify(other, max_call_depth=0), "call-depth limit"),
        (before.verify(other, max_qubits=0), "qubit limit"),
    ]:
        assert limited.verdict == VerificationVerdict.INCONCLUSIVE
        assert limited.diagnostic is not None
        assert reason in limited.diagnostic
    with pytest.raises(ValueError, match="options"):
        before.verify(after, max_zx_rewrites=-1)
    phase = source + "h q; p(theta) q; h q;"
    assert (
        verify(before, phase, method=VerificationMethod.ZX).verdict == VerificationVerdict.EQUIVALENT_UP_TO_GLOBAL_PHASE
    )
    for unsupported, reason in [
        (phase.replace("theta", "other"), "parameter"),
        (source + "rx(theta / 2) q;", "denominator 2"),
        (source + "rx(theta / 3) q;", "division by a literal 2 or 4"),
        (source + "rx(0.25 * theta) q;", "literal scale of ±0.5"),
    ]:
        rejected = before.verify(unsupported)
        assert rejected.verdict == VerificationVerdict.UNSUPPORTED
        assert rejected.diagnostic is not None
        assert reason in rejected.diagnostic


def test_verify_literal_precision() -> None:
    """A stored nonzero angle can be numerically negligible."""
    rotated = QUBIT + "p(1e-14) q;"
    assert verify(QUBIT, rotated).verdict == VerificationVerdict.EQUIVALENT
    assert verify(QUBIT, rotated, method=VerificationMethod.ZX).verdict == VerificationVerdict.NOT_EQUIVALENT


def test_verify_selected_readout() -> None:
    """Select a returned bit by result position and bit index."""
    source = 'OPENQASM 3; include "stdgates.inc"; qubit[2] q; bit[2] out;'
    readout = "out = measure q;"
    before = QCProgram.from_openqasm_str(source + readout)
    after = source + "x q[1];" + readout
    coherent = verify(QUBIT, before)
    assert coherent.verdict == VerificationVerdict.UNSUPPORTED
    assert coherent.diagnostic is not None
    assert "terminal readout" in coherent.diagnostic
    relation = VerificationRelation.TERMINAL_PROBABILITIES
    assert before.verify(after, relation=relation).verdict == VerificationVerdict.NOT_EQUIVALENT
    assert before.verify(after, relation=relation, observed_outputs=[(0, 0)]).verdict == VerificationVerdict.EQUIVALENT
    partial = "OPENQASM 3; qubit[2] q; bit out; out = measure q[0];"
    with pytest.raises(ValueError, match="readout destinations"):
        before.verify(partial, relation=relation, observed_outputs=[(0, 1)])
