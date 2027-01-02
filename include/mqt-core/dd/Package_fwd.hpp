/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file Package_fwd.hpp
/// Forward declarations and aliases for decision-diagram types.

#pragma once

#include "dd/Edge.hpp"
#include "dd/Node.hpp"

namespace dd {
class Package;

using VectorDD = Edge<vNode>;
using MatrixDD = Edge<mNode>;
} // namespace dd
