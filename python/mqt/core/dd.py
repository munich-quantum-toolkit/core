# Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Public dd module backed by the shared native extension."""

import sys

from mqt.core import _core

dd = _core.dd
dd.__file__ = _core.__file__
sys.modules[__name__] = dd
