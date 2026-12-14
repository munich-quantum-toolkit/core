/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file DDPackageInternals.hpp
/// Test access to the tables and storage of a DD package.

#pragma once

#include "dd/CachedEdge.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Package.hpp"

namespace dd {

/// DD package tests use these accessors to bound the work of an operation or to
/// build nodes by hand. Production code uses the public Package interface only.
struct PackageInternals {
  static auto& vUniqueTable(Package& p) { return p.vUniqueTable; }
  static auto& mUniqueTable(Package& p) { return p.mUniqueTable; }
  static auto& cUniqueTable(Package& p) { return p.cUniqueTable; }
  static auto& vMemoryManager(Package& p) { return p.vMemoryManager; }
  static auto& mMemoryManager(Package& p) { return p.mMemoryManager; }
  static auto& vectorAdd(Package& p) { return p.vectorAdd; }
  static auto& matrixAdd(Package& p) { return p.matrixAdd; }
  static auto& matrixVectorMultiplication(Package& p) {
    return p.matrixVectorMultiplication;
  }
  static auto& matrixMatrixMultiplication(Package& p) {
    return p.matrixMatrixMultiplication;
  }
  static auto& vectorInnerProduct(Package& p) { return p.vectorInnerProduct; }
  static auto& matrixTrace(Package& p) { return p.matrixTrace; }

  template <class Node>
  static CachedEdge<Node> add2(Package& p, const CachedEdge<Node>& x,
                               const CachedEdge<Node>& y, const Qubit var) {
    return p.add2(x, y, var);
  }
};

} // namespace dd
