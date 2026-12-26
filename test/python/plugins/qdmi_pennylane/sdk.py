# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Import the installed SDK before loading the QDMI plugin."""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from types import ModuleType

if TYPE_CHECKING or find_spec("pennylane2") is not None:
    import pennylane2 as qp
    from pennylane2.core import QuantumScript

    interface = "jax"
else:
    import pennylane as qp
    from pennylane.tape import QuantumScript

    interface = "autograd"

# PennyLane 2 registers Operator2 with Operator at runtime.
ops = cast("ModuleType", qp.ops)

__all__ = ["QuantumScript", "interface", "ops", "qp"]
