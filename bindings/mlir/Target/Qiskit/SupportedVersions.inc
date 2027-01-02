/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#ifndef MQT_QISKIT_VERSION
#define MQT_QISKIT_VERSION(minor, patch, release, range)
#endif

// Qiskit 2: minimum minor/patch, vendored release, eligible range.
// Ranges overlap; the newest eligible adapter wins.
MQT_QISKIT_VERSION(5, 0, 2.5.0, ">=2.5.0,<3.0.0")
MQT_QISKIT_VERSION(6, 0, 2.6.0, ">=2.6.0,<3.0.0")
