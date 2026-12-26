# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Preserve the distinction between generated target keys and explicit instruction names."""

from __future__ import annotations

__lazy_modules__ = {"typing"}

from typing import Any

from qiskit.transpiler import Target
from typing_extensions import override


class ProjectedTarget(Target):
    """A Qiskit target with local keys for variants of the same operation."""

    variant_keys: frozenset[str] = frozenset()

    @override
    def __getstate__(self) -> dict[str, Any]:
        return {**super().__getstate__(), "variant_keys": self.variant_keys}

    @override
    def __setstate__(self, state: Any) -> None:
        super().__setstate__(state)
        self.variant_keys = state["variant_keys"]
