# Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""MQT Core - The Backbone of the Munich Quantum Toolkit."""

from __future__ import annotations

__lazy_modules__ = {"mqt.core._warnings"}

from mqt.core._warnings import UntestedVersionWarning

__all__ = ["UntestedVersionWarning"]
