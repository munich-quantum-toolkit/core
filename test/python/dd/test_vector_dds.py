# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for VectorDDs in the MQT Core DD package."""

from __future__ import annotations

import gc

import numpy as np
import pytest

from mqt.core.dd import BasisStates, DDPackage


def test_vector_array_ownership() -> None:
    """Test vector array ownership and write access."""
    package = DDPackage(2)
    vector_dd = package.zero_state(2)
    vector = vector_dd.get_vector()

    assert vector.dtype == np.complex128
    assert vector.shape == (4,)
    assert vector.flags.c_contiguous
    assert vector.flags.writeable  # spellchecker:disable-line

    vector[0] = 2 + 3j
    assert np.allclose(vector_dd.get_vector(), [1, 0, 0, 0])

    view = vector[::2]
    del vector, vector_dd, package
    gc.collect()

    assert np.allclose(view, [2 + 3j, 0])
    view[0] = -1j
    assert np.allclose(view[0], -1j)


def test_basis_states() -> None:
    """Construct representative states through each Python binding."""
    package = DDPackage(3)
    states = (
        (package.basis_state(2, [BasisStates.plus, BasisStates.one]), [0, 0, 2**-0.5, 2**-0.5]),
        (package.ghz_state(3), [2**-0.5, 0, 0, 0, 0, 0, 0, 2**-0.5]),
        (package.w_state(3), np.array([0, 1, 1, 0, 1, 0, 0, 0]) / np.sqrt(3)),
    )
    for state, expected in states:
        np.testing.assert_allclose(state.get_vector(), expected)


def test_seeded_measurement() -> None:
    """Each explicit seed restarts the measurement on the supplied state."""
    package = DDPackage(8)
    state = package.basis_state(8, [BasisStates.plus] * 8)
    for seed in (0, 2**32 - 1):
        expected = package.measure_all(state, seed=seed)
        assert package.measure_all(state, seed=seed) == expected


def test_from_strided_vector() -> None:
    """Preserve offsets, negative strides, and read-only broadcast amplitudes."""
    package = DDPackage(3)
    values = np.arange(16, dtype=np.float64)
    vector = values + 1j * (values + 1)
    for view in (vector[1::2], vector[7::-1], np.broadcast_to(vector[3], (8,))):
        state = package.from_vector(view)
        package.garbage_collect(force=True)
        assert np.allclose(state.get_vector(), view)


def test_from_vector_dimensions() -> None:
    """Reject oversized vectors and retain scalar states across collection."""
    package = DDPackage(1)
    for length in (3, 4):
        with pytest.raises(ValueError, match=r"power of two|capacity"):
            package.from_vector(np.zeros(length, dtype=np.complex128))
    empty_package = DDPackage(0)
    for vector in (np.empty(0, dtype=np.complex128), np.array([0.25 + 0.5j])):
        state = empty_package.from_vector(vector)
        empty_package.garbage_collect(force=True)
        expected = vector if vector.size else np.array([1])
        assert np.allclose(state.get_vector(), expected)


def test_measurement_rejects_missing_qubits() -> None:
    """Reject qubits outside the state even when they fit in the package."""
    package = DDPackage(4)
    for width in (0, 2):
        state = package.zero_state(width)
        before = state.get_vector().copy()
        with pytest.raises(ValueError, match="outside the state"):
            package.measure_collapsing(state, width)
        assert np.array_equal(state.get_vector(), before)


@pytest.mark.parametrize("measure_all", [False, True])
def test_collapsing_measurement_rejects_other_package(*, measure_all: bool) -> None:
    """Reject states owned by another package before modifying them."""
    state = DDPackage(2).ghz_state(2)
    before = state.get_vector().copy()
    package = DDPackage(2)

    if measure_all:
        with pytest.raises(ValueError, match="different DDPackage"):
            package.measure_all(state, collapse=True)
    else:
        with pytest.raises(ValueError, match="different DDPackage"):
            package.measure_collapsing(state, 0)

    assert np.array_equal(state.get_vector(), before)


def test_operations_reject_other_package() -> None:
    """Reject DDs owned by another package in every operand position."""
    package = DDPackage(1)
    other = DDPackage(1).zero_state(1)
    state = package.zero_state(1)
    with pytest.raises(ValueError, match="different DDPackage"):
        package.vector_add(state, other)
    with pytest.raises(ValueError, match="different DDPackage"):
        package.matrix_vector_multiply(package.identity(), other)


def test_vector_operation_widths() -> None:
    """Reject mismatched widths while accepting zeros and implicit identity levels."""
    package = DDPackage(3)
    short = package.zero_state(1)
    wide = package.computational_basis_state(3, [False, False, True])
    for operation in (package.vector_add, package.inner_product, package.fidelity):
        with pytest.raises(ValueError, match="same number of qubits"):
            operation(short, wide)
    x = package.single_qubit_gate(np.array([[0, 1], [1, 0]], dtype=np.complex128), 2)
    with pytest.raises(ValueError, match="does not cover"):
        package.matrix_vector_multiply(x, short)

    zero = package.from_vector(np.zeros(8, dtype=np.complex128))
    np.testing.assert_array_equal(package.vector_add(zero, wide).get_vector(), wide.get_vector())
    assert package.inner_product(wide, zero) == package.fidelity(zero, wide) == 0
    assert package.matrix_vector_multiply(x, zero).is_zero_terminal()
    np.testing.assert_array_equal(package.matrix_vector_multiply(package.identity(), short).get_vector(), [1, 0])


def test_results_own_references() -> None:
    """Keep results alive across collection until Python drops them."""
    package = DDPackage(2)
    total = package.vector_add(package.zero_state(2), package.computational_basis_state(2, [True, True]))
    package.garbage_collect(force=True)
    assert np.allclose(total.get_vector(), [1, 0, 0, 1])
    assert not package.garbage_collect(force=True)

    del total
    assert package.garbage_collect(force=True)


def test_dd_keeps_package_alive() -> None:
    """Keep the package usable through a DD after the package object is dropped."""
    state = DDPackage(2).ghz_state(2)
    gc.collect()
    assert np.allclose(state.get_vector(), [2**-0.5, 0, 0, 2**-0.5])
    assert state.size() == 4


@pytest.mark.parametrize("width", [0, 1, 3])
def test_indexing(width: int) -> None:
    """Use logical vector length for positive and negative indices."""
    package = DDPackage(width)
    state = package.computational_basis_state(width, [True] * width)
    dense = state.get_vector()
    for index in range(-len(dense), len(dense)):
        assert state[index] == dense[index]
    for index in (-len(dense) - 1, len(dense), -(1 << 63)):
        with pytest.raises(IndexError):
            _ = state[index]


@pytest.mark.parametrize("width", [63, 64, 65])
def test_wide_indexing(width: int) -> None:
    """Normalize negative indices without overflowing the native width."""
    package = DDPackage(width)
    for index in (0, 1, -1, -2, -(1 << 63)):
        normalized = index % (1 << width)
        state = package.computational_basis_state(width, [bool(normalized & (1 << bit)) for bit in range(width)])
        assert state[index] == 1
        assert state[index + 1] == 0


def test_invalid_path() -> None:
    """Raise a Python exception for invalid vector path digits."""
    package = DDPackage(1)
    state = package.zero_state(1)
    with pytest.raises(ValueError, match="invalid digit"):
        state.get_amplitude(1, "2")
    assert state.get_amplitude(1, "0ignored") == 1
