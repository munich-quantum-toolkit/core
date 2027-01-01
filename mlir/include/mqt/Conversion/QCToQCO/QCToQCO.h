/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mlir/Pass/Pass.h"

namespace mlir {
#define GEN_PASS_DECL_QCTOQCO
#include "mqt/Conversion/QCToQCO/QCToQCO.h.inc"

#define GEN_PASS_REGISTRATION
#include "mqt/Conversion/QCToQCO/QCToQCO.h.inc"
} // namespace mlir
