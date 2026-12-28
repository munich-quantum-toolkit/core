#!/usr/bin/env python3
# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Check the subject of a Git commit message."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
    if lines and len(lines[0].rstrip()) > 72:
        sys.exit("Limit the commit subject to 72 characters, including the gitmoji.")
    if lines and lines[0].rstrip().endswith("."):
        sys.exit("Remove the period at the end of the commit subject.")
    if len(lines) > 1 and lines[1].strip() and not lines[1].startswith("#"):
        sys.exit("Separate the commit subject and body with a blank line.")
