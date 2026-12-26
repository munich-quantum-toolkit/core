# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Shared setup for the QDMI PennyLane tests."""

from __future__ import annotations

from importlib import import_module

import pytest


@pytest.fixture(scope="package")
def load_sdk() -> None:
    """Select the SDK before any fixture imports the plugin when both are installed."""
    import_module(".sdk", __package__)
