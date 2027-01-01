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

#include "nanobind/nanobind.h"

namespace mqt::bindings {

/// Register the shared native execution context.
void registerQDMIRuntime(nanobind::module_& module);

} // namespace mqt::bindings
