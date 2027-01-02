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

#include "mqt/Dialect/QIR/Utils/QIRProfile.h"

#include "mlir/Pass/Pass.h"

#include <memory>

namespace mlir {

#define GEN_PASS_DECL_QCTOQIR
#include "mqt/Conversion/QCToQIR/QCToQIR.h.inc"

#define GEN_PASS_REGISTRATION
#include "mqt/Conversion/QCToQIR/QCToQIR.h.inc"
} // namespace mlir
