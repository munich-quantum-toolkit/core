# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Trace a PennyLane measurement predicate with symbolic scalar inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import autoray
import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin
from typing_extensions import override

if TYPE_CHECKING:
    from numpy.typing import DTypeLike
    from pennylane2.ops import MeasurementValue

_Instruction = str | int | tuple[str, int, int]
_Scalar = int | np.int64 | np.bool_
_ARITHMETIC = {"add": "add", "subtract": "sub", "multiply": "mul", "bitwise_xor": "bit_xor"}


@dataclass(eq=False, slots=True)
class _Value(NDArrayOperatorsMixin):
    """The scalar type and magnitude bound of one symbolic result."""

    ops: list[_Instruction]
    limit: int
    index: int
    bound: _Scalar = 1

    def __bool__(self) -> bool:
        msg = "Use PennyLane measurement operators instead of Python control flow"
        raise TypeError(msg)

    def astype(self, dtype: DTypeLike) -> _Value:
        # PennyLane casts the measurement to the scalar type for 2 * bit.
        if np.dtype(dtype) != np.dtype(np.int64):
            msg = "Expected an integer measurement expression"
            raise TypeError(msg)
        return _Value(self.ops, self.limit, self.index, np.int64(self.bound))

    def _emit(self, op: _Instruction, bound: _Scalar) -> _Value:
        if len(self.ops) >= self.limit:
            msg = "PennyLane measurement expression is too large to expand"
            raise ValueError(msg)
        self.ops.append(op)
        return _Value(self.ops, self.limit, len(self.ops) - 1, bound)

    def _operand(self, value: object) -> _Value:
        if isinstance(value, _Value) and value.ops is self.ops:
            return value
        if isinstance(value, (int, np.signedinteger, np.bool_)):
            if not -(1 << 63) <= int(value) < 1 << 63:
                msg = "Measurement literal must fit in a signed 64-bit integer"
                raise ValueError(msg)
            return self._emit(int(value), np.int64(value) if isinstance(value, np.signedinteger) else value)
        msg = "Expected an integer or a measurement from this condition"
        raise TypeError(msg)

    @override
    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *args: object, **kwargs: object) -> _Value:
        if method != "__call__" or kwargs or len(args) not in {1, 2}:
            msg = f"Unsupported measurement operation {ufunc.__name__}.{method}"
            raise TypeError(msg)
        name = ufunc.__name__
        left = self._operand(args[0])
        right = self._operand(args[-1])
        a, b = left.bound, right.bound
        numpy = isinstance(a, np.generic) or isinstance(b, np.generic)
        # PennyLane dispatches XOR on the left operand.
        if name == "bitwise_xor" and isinstance(a, np.generic):
            name = "logical_xor"
        if name in {"logical_not", "logical_and", "logical_or", "logical_xor"}:
            return self._emit((name, left.index, right.index), np.True_)
        if name in {"equal", "not_equal", "less", "less_equal", "greater", "greater_equal"}:
            return self._emit((name, left.index, right.index), np.True_ if numpy else True)
        if name not in _ARITHMETIC:
            msg = f"Unsupported measurement operation {name}"
            raise TypeError(msg)
        op = _ARITHMETIC[name]
        if isinstance(a, (bool, np.bool_)) and isinstance(b, (bool, np.bool_)):
            if numpy:
                # NumPy adds booleans by OR and rejects their subtraction.
                ufunc(a, b)
                return self._emit(("logical_or" if op == "add" else op, left.index, right.index), np.True_)
            if op == "bit_xor":
                return self._emit((op, left.index, right.index), bound=True)
        x, y = abs(int(a)), abs(int(b))
        magnitude = x * y if name == "multiply" else x + y
        if magnitude > np.iinfo(np.int64).max:
            msg = "Measurement arithmetic must fit in a signed 64-bit integer"
            raise ValueError(msg)
        return self._emit((op, left.index, right.index), np.int64(magnitude) if numpy else magnitude)


# PennyLane uses Python operators for arithmetic and autoray for logical operations.
autoray.register_backend(_Value, "builtins")


def trace(value: MeasurementValue, limit: int) -> tuple[list[_Instruction], bool]:
    """Trace the measurement predicate once in PennyLane's input order.

    Args:
        value: The predicate on the tape.
        limit: Bound the work when PennyLane expands reused subexpressions.

    Returns:
        Instructions ending in the predicate, and branch polarity.

    Raises:
        TypeError: If the predicate does not return a symbolic scalar.
    """
    ops: list[_Instruction] = [m.meas_uid for m in value.measurements]
    inputs = [_Value(ops, limit, i) for i in range(len(ops))]
    result = value.processing_fn(*inputs)
    if not isinstance(result, _Value) or result.ops is not ops:
        msg = "Expected a symbolic PennyLane measurement condition"
        raise TypeError(msg)
    # Keep complementary tests on one measurement in the same branch.
    index, on_one = result.index, True
    while True:
        op = ops[index]
        if not isinstance(op, tuple):
            break
        name, lhs, rhs = op
        if name == "logical_not":
            index, on_one = lhs, not on_one
        elif name in {"equal", "not_equal"} and isinstance(ops[lhs], str) and ops[rhs] in {0, 1}:
            index = lhs
            if (name == "equal") != bool(ops[rhs]):
                on_one = not on_one
        else:
            break
    return ops[: index + 1], on_one
